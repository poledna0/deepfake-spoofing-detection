"""Treina uma ResNet50 por representação do ASVspoof PA 2019 na P1."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from espectrogramas.representacoes import TIPOS
from experimentos.dados_p1 import caminhos_npz, conferir_npz, ler_rodada, registros_acervo
from experimentos.avaliador_2019 import SHA256, oficial, referencia_dev
from experimentos.metricas import medir
from preparacao_dados.carregamento import dataset_registros, ler_matriz
from preparacao_dados.gerar_catalogos import PARTICOES, ler_configuracao


def argumentos(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("preparacao_dados/config.txt"))
    parser.add_argument("--grupo", type=int, choices=range(3), default=0)
    parser.add_argument("--lote", type=int, default=8)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--epocas-cabeca", type=int, default=5)
    parser.add_argument("--epocas-ajuste", type=int, default=10)
    parser.add_argument("--paciencia", type=int, default=3, help="Épocas sem melhora por fase")
    parser.add_argument("--ajuste", choices=("conv5", "completo"), default="conv5")
    parser.add_argument("--taxa-ajuste", type=float, default=1e-5)
    parser.add_argument("--saida", type=Path, help="Pasta nova para esta execução")
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument("--conferir", action="store_true", help="Validar somente os CSVs")
    modos.add_argument("--conferir-npz", action="store_true", help="Conferir os mapas de treino e dev da rodada")
    modos.add_argument("--conferir-acervo", action="store_true", help="Conferir as quatro partições completas, incluindo extras")
    parser.add_argument("--tipos", nargs="+", choices=(*TIPOS, "todos"),
                        help="Mapas a treinar ou conferir. Use todos para os sete")
    modos.add_argument("--teste-rapido", action="store_true", help="Pelo menos um lote por partição, uma época por fase")
    parser.add_argument("--exigir-gpu", action="store_true", help="Interromper se o TensorFlow só encontrar CPU")
    parser.add_argument("--cpu", action="store_true", help="Ignorar a seção [gpu] e usar somente CPU")
    args = parser.parse_args(argv)
    args.gpu = args.memoria_gpu_mib = None
    args.pausa_ms = 0
    args.tempo_ativo_pct = 100
    if not (args.cpu or args.conferir or args.conferir_npz or args.conferir_acervo):
        config = ler_configuracao(args.config)
        if "gpu" in config:
            gpu = config["gpu"]
            args.gpu = gpu.getint("indice", -1)
            gib = gpu.getfloat("memoria_gib", 0)
            args.pausa_ms = gpu.getint("pausa_ms", 0)
            args.tempo_ativo_pct = gpu.getint("tempo_ativo_pct", 100)
            if not 1 <= args.tempo_ativo_pct <= 100:
                parser.error("tempo_ativo_pct precisa estar entre 1 e 100")
            if args.gpu < 0 or not np.isfinite(gib) or gib < 1 / 1024 or args.pausa_ms < 0:
                parser.error("Em [gpu] informe indice >= 0, memoria_gib positiva e pausa_ms >= 0")
            args.memoria_gpu_mib = int(gib * 1024)
    if args.exigir_gpu and args.gpu is None:
        parser.error("Para usar GPU configure [gpu] com indice e memoria_gib e remova --cpu")
    if args.tipos and "todos" in args.tipos and len(args.tipos) != 1:
        parser.error("Use todos sozinho ou liste os tipos desejados")
    if not args.tipos:
        args.tipos = TIPOS if args.conferir_npz or args.conferir_acervo else ("stft",)
    else:
        args.tipos = TIPOS if args.tipos == ["todos"] else tuple(dict.fromkeys(args.tipos))
    if min(args.lote, args.epocas_cabeca, args.paciencia) < 1 or args.epocas_ajuste < 0:
        parser.error("Use valores positivos. Apenas --epocas-ajuste aceita zero.")
    if not np.isfinite(args.taxa_ajuste) or args.taxa_ajuste <= 0:
        parser.error("Informe uma taxa de ajuste positiva e finita")
    if not 0 <= args.semente < 2**32:
        parser.error("A semente precisa estar entre 0 e 4294967295")
    if args.teste_rapido:
        if args.lote > 7200:
            parser.error("Teste rápido limitado a 3.600 gravações por classe")
        args.epocas_cabeca = args.epocas_ajuste = 1
    return args


def configurar_gpu(config, indice, memoria):
    if indice is None:
        config.set_visible_devices([], "GPU")
        return []
    gpus = config.list_physical_devices("GPU")
    if indice >= len(gpus):
        raise RuntimeError(f"GPU {indice} indisponível. Dispositivos visíveis: {gpus}")
    gpu = gpus[indice]
    config.set_visible_devices([gpu], "GPU")
    config.set_logical_device_configuration(gpu, [config.LogicalDeviceConfiguration(memory_limit=memoria)])
    print(f"GPU {gpu.name} | teto de alocação do TensorFlow {memoria} MiB", flush=True)
    return [gpu]


def criar_modelo(keras, tipo):
    base = keras.applications.ResNet50(include_top=False, weights="imagenet", pooling="avg",
                                      input_shape=(224, 224, 3))
    base.trainable = False
    entrada = keras.Input((224, 224, 3), name=tipo)
    x = keras.applications.resnet.preprocess_input(entrada)
    x = base(x, training=False)
    x = keras.layers.Dropout(0.3)(x)
    saida = keras.layers.Dense(1, dtype="float32", name="logit_spoof")(x)
    return keras.Model(entrada, saida, name=f"{tipo}_resnet50")


def liberar_ajuste(modelo, keras, ajuste="conv5"):
    base = modelo.get_layer("resnet50")
    base.trainable = True
    for camada in base.layers:
        camada.trainable = ((ajuste == "completo" or camada.name.startswith("conv5_"))
                            and not isinstance(camada, keras.layers.BatchNormalization))
    if not base.trainable_weights:
        raise RuntimeError("Nenhum peso do estágio conv5 foi liberado")


def salvar_escores(caminho, registros, escores):
    campos = ["id", "locutor", "rotulo", "condicao_acustica", "ataque"]
    with caminho.open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["base", "particao", *campos, "logit_spoof", "escore_cm"])
        for registro, valor in zip(registros, escores, strict=True):
            escritor.writerow(["2019-pa", "dev", *(registro[c] for c in campos), valor, -valor])


def resumir_condicoes(destino, registros, escores):
    condicoes = np.array([r["condicao_acustica"] for r in registros])
    classes = np.array([r["classe"] for r in registros])
    erros = []
    with (destino / "condicoes_dev.csv").open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(["condicao_acustica", "bonafide", "spoof", "eer", "auc"])
        for codigo in np.unique(condicoes):
            mascara = condicoes == codigo
            genuinos, ataques = np.bincount(classes[mascara], minlength=2)
            metricas = medir(classes[mascara], escores[mascara])
            erros.append(metricas["eer"])
            escritor.writerow([codigo, genuinos, ataques, metricas["eer"], metricas["auc"]])
    return {"eer_medio_condicoes": float(np.mean(erros)), "desvio_eer_condicoes": float(np.std(erros))}


def pausa_lote(segundos, tempo_ativo_pct, pausa_ms):
    """Alterna tempo de trabalho e descanso do processo, respeitando a pausa mínima."""
    return max(pausa_ms / 1000, segundos * (100 - tempo_ativo_pct) / tempo_ativo_pct)


def criar_selecao(keras, dev, registros, destino, paciencia, teste_rapido, pausa_ms, tempo_ativo_pct, taxas):
    """Uma única passagem pelo dev por época. O melhor EER vale para as duas fases."""
    classes = [r["classe"] for r in registros]

    class Selecao(keras.callbacks.Callback):
        melhor = None

        def on_train_batch_begin(self, batch, logs=None):
            self.inicio_lote = perf_counter()

        def on_train_batch_end(self, batch, logs=None):
            pausa = pausa_lote(perf_counter() - self.inicio_lote, tempo_ativo_pct, pausa_ms)
            if pausa:
                sleep(pausa)

        on_predict_batch_begin = on_train_batch_begin
        on_predict_batch_end = on_train_batch_end

        def on_epoch_begin(self, epoch, logs=None):
            self.inicio = perf_counter()

        def on_train_begin(self, logs=None):
            self.sem_melhora = 0

        def on_epoch_end(self, epoch, logs=None):
            fim_treino = perf_counter()
            limitar = pausa_ms or tempo_ativo_pct < 100
            escores = self.model.predict(dev, verbose=0, callbacks=[self] if limitar else []).reshape(-1)
            metricas = medir(classes, escores, taxas)
            logs["val_eer"] = metricas["eer"]
            if taxas is not None:
                print(f"min t-DCF dev {metricas['min_tdcf']:.6f}", flush=True)
            linha = {
                "fase": self.fase, "epoca": epoch + 1, "loss": float(logs["loss"]), **metricas,
                "segundos_treino": round(fim_treino - self.inicio, 3),
                "segundos_dev": round(perf_counter() - fim_treino, 3),
            }
            if not np.isfinite(linha["loss"]):
                raise FloatingPointError("Perda inválida no treino")
            with (destino / "historico.csv").open("a", newline="", encoding="utf-8") as arquivo:
                escritor = csv.DictWriter(arquivo, fieldnames=linha.keys())
                if arquivo.tell() == 0:
                    escritor.writeheader()
                escritor.writerow(linha)
            print(f"\n{self.fase} {epoch+1} | EER dev {linha['eer']:.3%} | AUC {linha['auc']:.5f} "
                  f"| treino {linha['segundos_treino']:.1f}s | dev {linha['segundos_dev']:.1f}s", flush=True)
            if self.melhor is None or linha["eer"] < self.melhor["eer"]:
                self.melhor = linha
                self.sem_melhora = 0
                temporario = destino / "temporario.keras"
                self.model.save(temporario)
                temporario.replace(destino / "melhor.keras")
                salvar_escores(destino / "escores_dev.csv", registros, escores)
                resumo = linha.copy()
                if not teste_rapido:
                    resumo.update(resumir_condicoes(destino, registros, escores))
                (destino / "melhor.json").write_text(json.dumps(resumo, indent=2), encoding="utf-8")
            else:
                self.sem_melhora += 1
                if self.sem_melhora >= paciencia:
                    self.model.stop_training = True

    return Selecao()


def versao_codigo():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def treinar(args, raiz, pasta, dados):
    oficial()
    geral = ler_configuracao(args.config.resolve())["geral"]
    pasta_asv = geral.get("asv_dev", "").strip()
    referencia = None
    if pasta_asv:
        referencia = referencia_dev((args.config.resolve().parent / pasta_asv).resolve(), args.grupo)
    elif not args.teste_rapido:
        raise ValueError("Configure asv_dev na seção [geral] para calcular o min t-DCF do treino completo")

    import tensorflow as tf

    keras = tf.keras
    gpus = configurar_gpu(tf.config, args.gpu, args.memoria_gpu_mib)
    if gpus:
        print(f"Tempo ativo alvo por lote: {args.tempo_ativo_pct}% | pausa mínima: {args.pausa_ms} ms", flush=True)
    tipo, = args.tipos
    print(f"Dispositivos GPU: {gpus or 'nenhum, execução em CPU'}")
    keras.utils.set_random_seed(args.semente)

    datasets = {}
    for parte, registros in dados.items():
        pares = [(r[tipo], r["classe"]) for r in registros]
        for classe in (0, 1):
            exemplo = next(c for c, alvo in pares if alvo == classe)
            ler_matriz(raiz / exemplo, tipo)
        datasets[parte] = dataset_registros(pares, raiz, tipo, lote=args.lote,
                                            treino=parte == "train", semente=args.semente)

    contagens = np.bincount([r["classe"] for r in dados["train"]])
    pesos = {i: float(contagens.sum() / (2 * n)) for i, n in enumerate(contagens)}
    fases = [("cabeca", args.epocas_cabeca, 1e-3), ("ajuste", args.epocas_ajuste, args.taxa_ajuste)]
    modo = "teste" if args.teste_rapido else "treino"
    destino = args.saida or Path("experimentos/saida") / f"grupo_{args.grupo}" / datetime.now().strftime(
        f"{modo}_{tipo}_%Y%m%d_%H%M%S")
    destino.mkdir(parents=True, exist_ok=False)
    print(f"Resultados em {destino.resolve()}", flush=True)
    hashes = {}
    for parte in dados:
        resumo = hashlib.sha256()
        with (pasta / f"{parte}_2019.csv").open("rb") as arquivo:
            for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
                resumo.update(bloco)
        hashes[parte] = resumo.hexdigest()
    parametros = {
        "avaliador_2019_sha256": SHA256, "asv_dev": referencia,
        **vars(args), "saida": destino.resolve(), "espectrogramas": raiz, "catalogos": pasta,
        "sha256": hashes, "pesos_classes": pesos, "fases": fases, "tensorflow": tf.__version__,
        "keras": keras.__version__, "gpus": [gpu.name for gpu in gpus],
        "commit": versao_codigo(), "numpy": np.__version__,
        "quantidades": {parte: len(registros) for parte, registros in dados.items()},
    }
    (destino / "config.json").write_text(json.dumps(parametros, indent=2, default=str), encoding="utf-8")
    selecao = criar_selecao(keras, datasets["dev"], dados["dev"], destino, args.paciencia, args.teste_rapido,
                            args.pausa_ms, args.tempo_ativo_pct, referencia["taxas"] if referencia else None)
    modelo = criar_modelo(keras, tipo)
    for fase, epocas, taxa in fases:
        if epocas == 0:
            continue
        if fase == "ajuste":
            modelo.load_weights(destino / "melhor.keras")
            liberar_ajuste(modelo, keras, args.ajuste)
        modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=taxa, clipnorm=1.0),
                       loss=keras.losses.BinaryCrossentropy(from_logits=True), jit_compile=False)
        selecao.fase = fase
        print(f"Fase {fase} | taxa {taxa} | pesos das classes {pesos}", flush=True)
        callbacks = [keras.callbacks.TerminateOnNaN(), selecao]
        if fase == "ajuste" and args.ajuste == "completo":
            callbacks.append(keras.callbacks.ReduceLROnPlateau(
                monitor="val_eer", mode="min", factor=0.5, patience=3, min_lr=1e-7, verbose=1))
        modelo.fit(datasets["train"], epochs=epocas, class_weight=pesos, shuffle=False,
                   callbacks=callbacks, verbose="auto")
    print(f"Melhor EER de desenvolvimento: {selecao.melhor['eer']:.3%} | {destino}")
    if args.teste_rapido:
        print("Teste de funcionamento com amostra reduzida. Descarte as métricas para a pesquisa.")


def treinar_sequencia(args):
    """Cada filho termina e libera o contexto CUDA antes do próximo mapa."""
    modo = "teste" if args.teste_rapido else "treino"
    destino = args.saida or Path("experimentos/saida") / f"grupo_{args.grupo}" / datetime.now().strftime(
        f"{modo}_serie_%Y%m%d_%H%M%S")
    destino.mkdir(parents=True, exist_ok=False)
    comuns = [sys.executable, "-m", "experimentos.treinar_p1", "--config", str(args.config)]
    for chave in ("grupo", "lote", "semente", "epocas_cabeca", "epocas_ajuste", "paciencia",
                  "ajuste", "taxa_ajuste"):
        valor = getattr(args, chave)
        if valor is not None:
            comuns.extend(["--" + chave.replace("_", "-"), str(valor)])
    for opcao in ("teste_rapido", "exigir_gpu", "cpu"):
        if getattr(args, opcao):
            comuns.append("--" + opcao.replace("_", "-"))
    for tipo in args.tipos:
        print(f"Treinando {tipo} em {destino / tipo}", flush=True)
        subprocess.run([*comuns, "--tipos", tipo, "--saida", str(destino / tipo)], check=True)


def main():
    args = argumentos()
    config = args.config.resolve()
    if args.conferir_npz or args.conferir_acervo:
        tipos = args.tipos
        if args.conferir_acervo:
            raiz, pasta = caminhos_npz(config)
            dados = {nome: registros_acervo(pasta, raiz, nome, tipos) for nome in PARTICOES}
            escopo = "acervo"
        else:
            raiz, _, dados = ler_rodada(config, args.grupo, tipos=tipos)
            escopo = f"grupo_{args.grupo}"
        ausentes = [tipo for tipo in tipos if not (raiz / tipo).is_dir()]
        if ausentes:
            raise FileNotFoundError(f"Pastas ausentes em {raiz}: {', '.join(ausentes)}. "
                                    "Confira a raiz ou selecione os mapas transferidos com --tipos.")
        print("Tipos selecionados:", ", ".join(tipos), flush=True)
        destino = args.saida or Path("experimentos/saida") / escopo / datetime.now().strftime(
            "conferencia_%Y%m%d_%H%M%S")
        destino.mkdir(parents=True, exist_ok=False)
        conferir_npz(raiz, dados, destino / "conferencia.csv", tipos)
        return
    if len(args.tipos) > 1 and not args.conferir:
        treinar_sequencia(args)
        return
    raiz, pasta, dados = ler_rodada(config, args.grupo, args.teste_rapido, args.semente, args.tipos, args.lote)
    if args.conferir:
        print(f"CSVs do grupo {args.grupo} conferidos. Raiz configurada para os NPZs: {raiz}")
        return
    treinar(args, raiz, pasta, dados)


if __name__ == "__main__":
    main()
