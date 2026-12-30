"""Executa um protocolo registrado, um modelo por pasta e por processo."""

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from espectrogramas.representacoes import TIPOS
from experimentos.comum.recursos import aguardar_gpu, versao_codigo
from experimentos.p1_treino_2019.treinar import argumentos
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver

OPCOES = ("arquitetura", "criterio", "grupo", "semente", "lote", "ajuste", "taxa_ajuste",
          "epocas_cabeca", "epocas_ajuste", "paciencia")


def comando(protocolo, config, tipo, saida, teste=False):
    secao = ler_configuracao(protocolo)["treino"]
    if set(secao) - set(OPCOES) - {"entrada"} or not set(OPCOES) <= set(secao):
        raise ValueError("O protocolo deve declarar exatamente todas as opções de treino")
    cli = ["--config", str(config), "--tipos", tipo, "--saida", str(saida)]
    for opcao in OPCOES:
        cli.extend(["--" + opcao.replace("_", "-"), secao[opcao]])
    if "entrada" in secao:
        cli.extend(["--entrada", secao["entrada"]])
    if "gpu" in ler_configuracao(config):
        cli.append("--exigir-gpu")
    if teste:
        cli.append("--teste-rapido")
    argumentos(cli)
    return [sys.executable, "-m", "experimentos.p1_treino_2019", *cli]


def conferir_resultado(pasta):
    config = json.loads((pasta / "config.json").read_text())
    melhor = json.loads((pasta / "melhor.json").read_text())
    with (pasta / "historico.csv").open() as f:
        historico = list(csv.DictReader(f))
    criterio = config["criterio"]
    if melhor[criterio] != min(float(l[criterio]) for l in historico):
        raise ValueError(f"Seleção inconsistente em {pasta}")
    if not (pasta / "melhor.keras").is_file():
        raise ValueError(f"Checkpoint ausente em {pasta}")
    return config, melhor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocolo", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--saida", required=True, type=Path)
    args = parser.parse_args()
    protocolo = args.protocolo.expanduser().resolve()
    config = args.config.expanduser().resolve()
    saida = args.saida.expanduser().resolve()
    for tipo in TIPOS:
        comando(protocolo, config, tipo, saida / tipo)
    saida.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(protocolo, saida / "protocolo.txt")
    maquina = ler_configuracao(config)
    for chave in ("saida", "espectrogramas", "asv_dev", "asv_eval"):
        if maquina["geral"].get(chave, "").strip():
            maquina["geral"][chave] = str(resolver(maquina["geral"][chave], config))
    with (saida / "maquina.txt").open("w", encoding="utf-8") as f:
        maquina.write(f)
    manifesto = {
        "commit": versao_codigo(), "inicio_utc": datetime.now(timezone.utc).isoformat(),
        "protocolo_sha256": hashlib.sha256(protocolo.read_bytes()).hexdigest(),
        "config_original_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "config_sha256": hashlib.sha256((saida / "maquina.txt").read_bytes()).hexdigest(),
        "tipos": TIPOS, "protocolo": dict(ler_configuracao(protocolo)["treino"]),
    }
    (saida / "manifesto.json").write_text(json.dumps(manifesto, indent=2), encoding="utf-8")
    # O snapshot local fixa caminhos e recursos usados pelos subprocessos.
    protocolo, config = saida / "protocolo.txt", saida / "maquina.txt"
    gpu = dict(ler_configuracao(config)["gpu"]) if "gpu" in ler_configuracao(config) else {}
    linhas = []
    for tipo in TIPOS:
        aguardar_gpu(gpu)
        if tipo == TIPOS[0]:
            teste = saida / "teste-rapido"
            with (saida / "teste-rapido.log").open("w") as log:
                subprocess.run(comando(protocolo, config, tipo, teste, True),
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            conferir_resultado(teste)
        pasta = saida / tipo
        print(f"{datetime.now(timezone.utc).isoformat()} Iniciando {pasta}", flush=True)
        with (saida / f"{tipo}.log").open("w") as log:
            subprocess.run(comando(protocolo, config, tipo, pasta),
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        c, m = conferir_resultado(pasta)
        linhas.append({"tipo": tipo, "arquitetura": c["arquitetura"], "semente": c["semente"],
                       "criterio": c["criterio"], "eer_dev": m["eer"], "min_tdcf_dev": m["min_tdcf"],
                       "epoca": m["epoca"]})
        with (saida / "resumo_dev.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=linhas[0])
            w.writeheader()
            w.writerows(linhas)
    (saida / "concluido.json").write_text(json.dumps({"modelos": len(linhas)}))
    print("Protocolo concluído.", flush=True)


if __name__ == "__main__":
    main()
