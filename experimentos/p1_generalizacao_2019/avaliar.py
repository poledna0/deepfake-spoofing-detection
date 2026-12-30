"""Avalia os sete checkpoints congelados nas condições vistas e inéditas de 2019."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter, sleep

import numpy as np

from espectrogramas.representacoes import TIPOS
from experimentos.comum.avaliador_2019 import SHA256, oficial, taxas_asv
from experimentos.comum.dados_p1 import caminhos_npz, ler_rodada
from experimentos.comum.metricas import medir
from experimentos.comum.recursos import configurar_gpu, ler_gpu, pausa_lote, versao_codigo
from preparacao_dados.analisar_condicoes import analisar
from preparacao_dados.carregamento import dataset_registros
from preparacao_dados.dividir_condicoes import CONDICOES, grupo_acustico
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver

PARTES = ("vistas", "ineditas")
ASV_SHA256 = "bacf6335eb06dac8d33e8eda0eb7ed8451fc89d21b0c5d8d39d10ed1c72c081e"


def digest(caminho):
    resumo = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        for bloco in iter(lambda: arquivo.read(1024 * 1024), b""):
            resumo.update(bloco)
    return resumo.hexdigest()


def json_seguro(caminho, dados):
    temporario = caminho.with_suffix(".tmp")
    temporario.write_text(json.dumps(dados, indent=2, ensure_ascii=False), encoding="utf-8")
    temporario.replace(caminho)


def ler_csv(caminho):
    with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
        return list(csv.DictReader(arquivo))


def referencia_eval(caminho):
    if digest(caminho) != ASV_SHA256:
        raise ValueError("SHA-256 dos escores ASV eval de 2019 diverge da distribuição conferida")
    dados = np.loadtxt(caminho, dtype=str)
    if dados.ndim != 2 or dados.shape[1] != 3 or set(dados[:, 1]) != {"target", "nontarget", "spoof"}:
        raise ValueError("Escores ASV eval incompatíveis")
    valores = dados[:, 2].astype(float)
    if not np.isfinite(valores).all():
        raise ValueError("Escores ASV não finitos")
    grupos = [valores[dados[:, 1] == c] for c in ("target", "nontarget", "spoof")]
    taxas = taxas_asv(*grupos)
    _, limiar = oficial().compute_eer(grupos[0], grupos[1])
    return {"sha256": ASV_SHA256, "taxas": taxas, "limiar_asv": float(limiar),
            "quantidades": {c: len(g) for c, g in zip(("target", "nontarget", "spoof"), grupos, strict=True)},
            "escopo": "ASV eval PA 2019 completo, referência comum"}


def dados_teste(catalogos, grupo, desenvolvimento):
    """Exige as duas listas completas e locutores distintos do treino e dev."""
    dados = {}
    ids_anteriores = set()
    locutores_origem = {r["locutor"] for linhas in desenvolvimento.values() for r in linhas}
    for parte in PARTES:
        caminho = catalogos / "p1" / f"grupo_{grupo}" / f"eval_2019_{parte}.csv"
        resumo, ids, locutores = analisar(caminho, "eval")
        reservada = parte == "ineditas"
        esperadas = {c for c in CONDICOES if (grupo_acustico(c) == grupo) == reservada}
        if {r[1] for r in resumo} != esperadas or any(r[2:4] != (670, 4320) for r in resumo):
            raise ValueError(f"Condições ou contagens inesperadas em {caminho}")
        if ids & ids_anteriores or locutores & locutores_origem:
            raise ValueError("Vazamento entre treino/dev e teste, ou IDs repetidos nos testes")
        ids_anteriores.update(ids)
        registros = ler_csv(caminho)
        for r in registros:
            if not r["id"].startswith("PA_E_") or not r["id"][5:].isdigit():
                raise ValueError("ID de avaliação inválido")
            for tipo in TIPOS:
                esperado = f"{tipo}/2019-pa/ASVspoof2019_PA_eval/flac/{r['id']}.npz"
                if r[tipo] != esperado:
                    raise ValueError(f"Caminho incompatível de {r['id']} para {tipo}")
        dados[parte] = registros
    return dados


def preparar(config, destino):
    configuracao = ler_configuracao(config)
    geral = configuracao["geral"]
    if "gpu" in configuracao:
        ler_gpu(configuracao["gpu"])
    raiz, catalogos = caminhos_npz(config)
    grupo = geral.getint("grupo", 0)
    if grupo not in range(3):
        raise ValueError("Grupo precisa ser 0, 1 ou 2")
    _, _, origem = ler_rodada(config, grupo, tipos=TIPOS)
    dados_teste(catalogos, grupo, origem)
    asv = resolver(geral["asv_eval"], config)
    referencia = referencia_eval(asv)
    registros = {}
    for tipo in TIPOS:
        pasta = resolver(configuracao["modelos"][tipo], config)
        c = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
        if c["grupo"] != grupo or c["tipos"] != [tipo]:
            raise ValueError(f"Checkpoint incompatível com a rodada de {tipo}")
        for parte in ("train", "dev"):
            arquivo = catalogos / "p1" / f"grupo_{grupo}" / f"{parte}_2019.csv"
            if c["sha256"][parte] != digest(arquivo):
                raise ValueError(f"Catálogo de {parte} mudou desde o treino de {tipo}")
        escores_dev = ler_csv(pasta / "escores_dev.csv")
        if [r["id"] for r in escores_dev] != [r["id"] for r in origem["dev"]]:
            raise ValueError(f"Ordem dos escores dev incompatível em {tipo}")
        classes = np.array([r["classe"] for r in origem["dev"]])
        escores = np.array([float(r["logit_spoof"]) for r in escores_dev])
        m = json.loads((pasta / "melhor.json").read_text(encoding="utf-8"))
        if abs(medir(classes, escores)["eer"] - m["eer"]) > 1e-10:
            raise ValueError(f"Métricas dev não conferem em {tipo}")
        _, limiar = oficial().compute_eer(-escores[classes == 0], -escores[classes == 1])
        registros[tipo] = {
            "pasta": str(pasta), "modelo_sha256": digest(pasta / "melhor.keras"),
            "escores_dev_sha256": digest(pasta / "escores_dev.csv"),
            "config_sha256": digest(pasta / "config.json"), "limiar_cm_dev": float(limiar),
            "dev_eer": m["eer"], "dev_min_tdcf": m["min_tdcf"],
        }
    arquivos = {parte: catalogos / "p1" / f"grupo_{grupo}" / f"eval_2019_{parte}.csv" for parte in PARTES}
    manifesto = {
        "experimento": "p1_generalizacao_2019", "criado_utc": datetime.now(timezone.utc).isoformat(),
        "commit": versao_codigo(), "grupo": grupo, "modelos": registros,
        "npz": str(raiz), "catalogos": {p: str(f) for p, f in arquivos.items()},
        "catalogos_sha256": {p: digest(f) for p, f in arquivos.items()},
        "asv": referencia, "avaliador_sha256": SHA256,
        "gpu": dict(configuracao["gpu"]) if "gpu" in configuracao else {},
        "lote": geral.getint("lote", 32),
    }
    if manifesto["lote"] < 1:
        raise ValueError("Lote deve ser positivo")
    destino.mkdir(parents=True, exist_ok=False)
    json_seguro(destino / "manifesto.json", manifesto)
    print(f"Manifesto congelado em {destino}. Sete modelos e duas listas conferidos.", flush=True)


def relatorio(registros, escores, taxas, limiar):
    classes = np.array([int(r["classe"]) for r in registros])
    resultado = medir(classes, escores, taxas)
    resultado.update({
        "audios": len(registros), "bonafide": int(sum(classes == 0)), "spoof": int(sum(classes == 1)),
        "rejeicao_genuinos_limiar_dev": float(np.mean(-escores[classes == 0] < limiar)),
        "aceitacao_replay_limiar_dev": float(np.mean(-escores[classes == 1] >= limiar)),
    })
    return resultado


def conferir_congelados(manifesto, tipo):
    modelo = manifesto["modelos"][tipo]
    pasta = Path(modelo["pasta"])
    for nome, chave in (("melhor.keras", "modelo_sha256"), ("config.json", "config_sha256"),
                        ("escores_dev.csv", "escores_dev_sha256")):
        if digest(pasta / nome) != modelo[chave]:
            raise ValueError(f"{tipo}: {nome} mudou após o congelamento")
    for parte in PARTES:
        if digest(Path(manifesto["catalogos"][parte])) != manifesto["catalogos_sha256"][parte]:
            raise ValueError(f"Lista de {parte} alterada")


def executar(destino, tipo):
    manifesto = json.loads((destino / "manifesto.json").read_text(encoding="utf-8"))
    conferir_congelados(manifesto, tipo)
    import tensorflow as tf

    gpu = manifesto["gpu"]
    recurso = ler_gpu(gpu) if gpu else {
        "gpu": None, "memoria_gpu_mib": None, "tempo_ativo_pct": 100, "pausa_ms": 0,
    }
    ativo, pausa = recurso["tempo_ativo_pct"], recurso["pausa_ms"]
    configurar_gpu(tf.config, recurso["gpu"], recurso["memoria_gpu_mib"])
    modelo = tf.keras.models.load_model(Path(manifesto["modelos"][tipo]["pasta"]) / "melhor.keras", compile=False)
    if modelo.input_shape not in ((None, 224, 224, 1), (None, 224, 224, 3)) or modelo.output_shape != (None, 1):
        raise ValueError("Formato do modelo incompatível com o carregador")
    pasta = destino / tipo
    pasta.mkdir(exist_ok=False)
    json_seguro(pasta / "ambiente.json", {
        "tensorflow": tf.__version__, "numpy": np.__version__, "python": sys.version,
        "inicio_utc": datetime.now(timezone.utc).isoformat(),
        "manifesto_sha256": digest(destino / "manifesto.json"),
    })
    for parte in PARTES:
        registros = ler_csv(Path(manifesto["catalogos"][parte]))
        dataset = dataset_registros([(r[tipo], int(r["classe"])) for r in registros],
                                    Path(manifesto["npz"]), tipo, lote=manifesto["lote"],
                                    canais=modelo.input_shape[-1])
        valores = []
        for lote, (imagens, _) in enumerate(dataset, 1):
            inicio = perf_counter()
            saida = modelo(imagens, training=False).numpy().reshape(-1)
            valores.append(saida)
            descanso = pausa_lote(perf_counter() - inicio, ativo, pausa)
            if descanso:
                sleep(descanso)
            if lote % 100 == 0:
                print(f"{tipo} {parte}: {lote} lotes avaliados", flush=True)
        escores = np.concatenate(valores)
        # medir também confere a contagem de escores e sua finitude.
        r = relatorio(registros, escores, manifesto["asv"]["taxas"], manifesto["modelos"][tipo]["limiar_cm_dev"])
        with (pasta / f"escores_{parte}.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["id", "rotulo", "condicao_acustica", "ataque", "logit_spoof", "escore_cm"])
            for linha, valor in zip(registros, escores, strict=True):
                w.writerow([linha["id"], linha["rotulo"], linha["condicao_acustica"], linha["ataque"], valor, -valor])
        grupos = []
        condicoes = np.array([x["condicao_acustica"] for x in registros])
        for codigo in sorted(set(condicoes)):
            mascara = condicoes == codigo
            amostra = [r for r, pertence in zip(registros, mascara, strict=True) if pertence]
            grupos.append({"condicao": codigo, **relatorio(amostra, escores[mascara], manifesto["asv"]["taxas"],
                                                         manifesto["modelos"][tipo]["limiar_cm_dev"])})
        json_seguro(pasta / f"metricas_{parte}.json", {"agregado": r, "condicoes": grupos})
        print(tipo, parte, r, flush=True)
    conferir_congelados(manifesto, tipo)
    json_seguro(pasta / "concluido.json", {"manifesto_sha256": digest(destino / "manifesto.json")})


def consolidar(destino):
    manifesto = json.loads((destino / "manifesto.json").read_text())
    linhas = []
    condicoes = []
    for tipo in TIPOS:
        pasta = destino / tipo
        conclusao = json.loads((pasta / "concluido.json").read_text())
        if conclusao["manifesto_sha256"] != digest(destino / "manifesto.json"):
            raise ValueError("Conclusão pertence a outro manifesto")
        detalhes = {p: json.loads((pasta / f"metricas_{p}.json").read_text()) for p in PARTES}
        partes = {p: detalhes[p]["agregado"] for p in PARTES}
        condicoes.extend({"tipo": tipo, "particao": p, **c} for p in PARTES for c in detalhes[p]["condicoes"])
        linhas.append({
            "tipo": tipo, "eer_dev": manifesto["modelos"][tipo]["dev_eer"],
            "min_tdcf_dev": manifesto["modelos"][tipo]["dev_min_tdcf"],
            "eer_vistas": partes["vistas"]["eer"], "eer_ineditas": partes["ineditas"]["eer"],
            "degradacao_eer_pp": 100 * (partes["ineditas"]["eer"] - partes["vistas"]["eer"]),
            "min_tdcf_vistas": partes["vistas"]["min_tdcf"], "min_tdcf_ineditas": partes["ineditas"]["min_tdcf"],
            "auc_vistas": partes["vistas"]["auc"], "auc_ineditas": partes["ineditas"]["auc"],
            **{f"{campo}_{parte}": partes[parte][campo] for parte in PARTES for campo in
               ("rejeicao_genuinos_limiar_dev", "aceitacao_replay_limiar_dev")},
        })
    with (destino / "comparacao.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=linhas[0])
        w.writeheader()
        w.writerows(linhas)
    with (destino / "condicoes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=condicoes[0])
        w.writeheader()
        w.writerows(condicoes)
    json_seguro(destino / "concluido.json", {"modelos": len(linhas)})
    print("Comparação dos sete modelos concluída.", flush=True)


def aguardar_gpu(manifesto):
    gpu = manifesto["gpu"]
    if not gpu:
        return
    limite = ler_gpu(gpu)["memoria_gpu_mib"] + 4096
    while True:
        linhas = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits",
             "-i", gpu["indice"]], text=True).strip().splitlines()
        if len(linhas) != 1:
            raise RuntimeError("Seleção de GPU ambígua")
        livre, uso = map(int, linhas[0].split(","))
        print(f"GPU {gpu['indice']} com {livre} MiB livres e {uso}% de uso", flush=True)
        if livre >= limite and uso < 20:
            return
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--preparar", action="store_true", help="Conferir e congelar o manifesto antes de inferir")
    parser.add_argument("--tipo", choices=TIPOS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.config = args.config.expanduser().resolve()
    destino = args.saida.expanduser().resolve()
    if args.preparar:
        preparar(args.config.resolve(), destino)
        return
    manifesto = json.loads((destino / "manifesto.json").read_text(encoding="utf-8"))
    if args.tipo:
        executar(destino, args.tipo)
        return
    trava = destino / "em_execucao"
    trava.mkdir()
    try:
        for tipo in TIPOS:
            conferir_congelados(manifesto, tipo)
            if (destino / tipo / "concluido.json").exists():
                continue
            if (destino / tipo).exists():
                raise ValueError(f"Execução incompleta em {destino / tipo}. Preserve essa pasta e use nova saída.")
            aguardar_gpu(manifesto)
            subprocess.run([sys.executable, "-m", "experimentos.p1_generalizacao_2019.avaliar",
                            "--config", str(args.config.resolve()), "--saida", str(destino), "--tipo", tipo],
                           check=True)
        consolidar(destino)
    finally:
        trava.rmdir()


if __name__ == "__main__":
    main()
