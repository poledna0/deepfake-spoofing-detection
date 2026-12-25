"""Treina uma ResNet50 com STFT do ASVspoof PA 2019 em uma rodada piloto da P1."""

import argparse
import csv
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np

from experimentos.dados_p1 import conferir_npz, ler_rodada
from experimentos.metricas import medir
from preparacao_dados.carregamento import dataset_registros, ler_matriz


def argumentos(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("preparacao_dados/config.txt"))
    parser.add_argument("--grupo", type=int, choices=range(3), default=0)
    parser.add_argument("--lote", type=int, default=8)
    parser.add_argument("--semente", type=int, default=42)
    parser.add_argument("--epocas-cabeca", type=int, default=5)
    parser.add_argument("--epocas-ajuste", type=int, default=10)
    parser.add_argument("--paciencia", type=int, default=3, help="Épocas sem melhora por fase")
    parser.add_argument("--saida", type=Path, help="Pasta nova para esta execução")
    modos = parser.add_mutually_exclusive_group()
    modos.add_argument("--conferir", action="store_true", help="Validar somente os CSVs")
    modos.add_argument("--conferir-npz", action="store_true", help="Abrir todos os NPZs de treino e dev e relatar falhas")
    modos.add_argument("--teste-rapido", action="store_true", help="16 áudios por partição, uma época por fase")
    parser.add_argument("--exigir-gpu", action="store_true", help="Interromper se o TensorFlow só encontrar CPU")
    args = parser.parse_args(argv)
    if min(args.lote, args.epocas_cabeca, args.paciencia) < 1 or args.epocas_ajuste < 0:
        parser.error("Use valores positivos. Apenas --epocas-ajuste aceita zero.")
    if not 0 <= args.semente < 2**32:
        parser.error("A semente precisa estar entre 0 e 4294967295")
    if args.teste_rapido:
        args.epocas_cabeca = args.epocas_ajuste = 1
    return args


def criar_modelo(keras):
    base = keras.applications.ResNet50(include_top=False, weights="imagenet", pooling="avg",
                                      input_shape=(224, 224, 3))
    base.trainable = False
    entrada = keras.Input((224, 224, 3), name="stft")
    x = keras.applications.resnet.preprocess_input(entrada)
    x = base(x, training=False)
    x = keras.layers.Dropout(0.3)(x)
    saida = keras.layers.Dense(1, dtype="float32", name="logit_spoof")(x)
    return keras.Model(entrada, saida, name="stft_resnet50")


def liberar_ajuste(modelo, keras):
    base = modelo.get_layer("resnet50")
    base.trainable = True
    for camada in base.layers:
        camada.trainable = (camada.name.startswith("conv5_")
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


def criar_selecao(keras, dev, registros, destino, paciencia, teste_rapido):
    """Uma única passagem pelo dev por época. O melhor EER vale para as duas fases."""
    classes = [r["classe"] for r in registros]

    class Selecao(keras.callbacks.Callback):
        melhor = None

        def on_epoch_begin(self, epoch, logs=None):
            self.inicio = perf_counter()

        def on_train_begin(self, logs=None):
            self.sem_melhora = 0

        def on_epoch_end(self, epoch, logs=None):
            fim_treino = perf_counter()
            escores = self.model.predict(dev, verbose=0).reshape(-1)
            metricas = medir(classes, escores)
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
    import tensorflow as tf

    keras = tf.keras
    gpus = tf.config.list_physical_devices("GPU")
    if args.exigir_gpu and not gpus:
        raise RuntimeError("O TensorFlow não detectou GPU. Confira a instalação antes de treinar.")
    print(f"Dispositivos GPU: {gpus or 'nenhum, execução em CPU'}")
    keras.utils.set_random_seed(args.semente)

    datasets = {}
    for parte, registros in dados.items():
        pares = [(r["stft"], r["classe"]) for r in registros]
        for classe in (0, 1):
            exemplo = next(c for c, alvo in pares if alvo == classe)
            ler_matriz(raiz / exemplo, "stft")
        datasets[parte] = dataset_registros(pares, raiz, "stft", lote=args.lote,
                                            treino=parte == "train", semente=args.semente)

    contagens = np.bincount([r["classe"] for r in dados["train"]])
    pesos = {i: float(contagens.sum() / (2 * n)) for i, n in enumerate(contagens)}
    fases = [("cabeca", args.epocas_cabeca, 1e-3), ("ajuste", args.epocas_ajuste, 1e-5)]
    modo = "teste" if args.teste_rapido else "treino"
    destino = args.saida or Path("experimentos/saida") / f"grupo_{args.grupo}" / datetime.now().strftime(
        f"{modo}_%Y%m%d_%H%M%S")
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
        **vars(args), "saida": destino.resolve(), "espectrogramas": raiz, "catalogos": pasta,
        "sha256": hashes, "pesos_classes": pesos, "fases": fases, "tensorflow": tf.__version__,
        "keras": keras.__version__, "gpus": [gpu.name for gpu in gpus],
        "commit": versao_codigo(), "numpy": np.__version__,
        "quantidades": {parte: len(registros) for parte, registros in dados.items()},
    }
    (destino / "config.json").write_text(json.dumps(parametros, indent=2, default=str), encoding="utf-8")
    selecao = criar_selecao(keras, datasets["dev"], dados["dev"], destino, args.paciencia, args.teste_rapido)
    modelo = criar_modelo(keras)
    for fase, epocas, taxa in fases:
        if epocas == 0:
            continue
        if fase == "ajuste":
            modelo.load_weights(destino / "melhor.keras")
            liberar_ajuste(modelo, keras)
        modelo.compile(optimizer=keras.optimizers.Adam(learning_rate=taxa, clipnorm=1.0),
                       loss=keras.losses.BinaryCrossentropy(from_logits=True), jit_compile=False)
        selecao.fase = fase
        print(f"Fase {fase} | taxa {taxa} | pesos das classes {pesos}", flush=True)
        modelo.fit(datasets["train"], epochs=epocas, class_weight=pesos, shuffle=False,
                   callbacks=[keras.callbacks.TerminateOnNaN(), selecao], verbose="auto")
    print(f"Melhor EER de desenvolvimento: {selecao.melhor['eer']:.3%} | {destino}")
    if args.teste_rapido:
        print("Teste de funcionamento com amostra reduzida. Descarte as métricas para a pesquisa.")


def main():
    args = argumentos()
    raiz, pasta, dados = ler_rodada(args.config.resolve(), args.grupo, args.teste_rapido, args.semente)
    if args.conferir_npz:
        destino = args.saida or Path("experimentos/saida") / f"grupo_{args.grupo}" / datetime.now().strftime(
            "conferencia_%Y%m%d_%H%M%S")
        destino.mkdir(parents=True, exist_ok=False)
        conferir_npz(raiz, dados, destino / "conferencia.csv")
        return
    if args.conferir:
        print(f"CSVs do grupo {args.grupo} conferidos. Raiz configurada para os NPZs: {raiz}")
        return
    treinar(args, raiz, pasta, dados)


if __name__ == "__main__":
    main()
