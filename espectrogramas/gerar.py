"""Executa as partições selecionadas em config.txt."""

import argparse
import configparser
import subprocess
import sys
from pathlib import Path


PASTA = Path(__file__).resolve().parent
ENTRADAS = {
    "treino_2019": ("2019-pa", "ASVspoof2019_PA_train"),
    "dev_2019": ("2019-pa", "ASVspoof2019_PA_dev"),
    "eval_2019": ("2019-pa", "ASVspoof2019_PA_eval"),
    "eval_2021": ("2021-pa", None),
    "real_2019": ("2019-pa-real", None),
}


def caminho_configurado(valor, pasta):
    caminho = Path(valor).expanduser()
    return (pasta / caminho).resolve()


def ler_configuracao(caminho):
    config = configparser.ConfigParser(interpolation=None)
    with caminho.open(encoding="utf-8-sig") as arquivo:
        config.read_file(arquivo)

    geral = config["geral"]
    entradas = config["entradas"]
    if not geral["saida"].strip():
        raise ValueError("Informe o diretório de saída na seção [geral].")
    saida = caminho_configurado(geral["saida"], caminho.parent)
    comuns = ["--saida", str(saida)]

    for chave in ("formato", "trabalhadores", "espaco_minimo_gb"):
        if geral.get(chave):
            comuns.extend(["--" + chave.replace("_", "-"), geral[chave]])
    for chave in ("tamanho", "limite", "tipos"):
        if geral.get(chave):
            comuns.extend(["--" + chave, *geral[chave].split()])
    for chave in ("nativo", "sobrescrever"):
        if geral.getboolean(chave, fallback=False):
            comuns.append("--" + chave)

    tarefas = []
    for nome, valor in entradas.items():
        if nome not in ENTRADAS:
            raise ValueError(f"Entrada desconhecida: {nome}")
        if not valor.strip():
            continue
        entrada = caminho_configurado(valor, caminho.parent)
        base, particao = ENTRADAS[nome]
        if not entrada.is_dir() or entrada.name.lower() != "flac":
            raise ValueError(f"{nome}: informe uma pasta flac existente: {entrada}")
        if particao and entrada.parent.name != particao:
            raise ValueError(f"{nome}: o caminho deve terminar em {particao}/flac")

        # O mesmo FLAC tem o mesmo destino quando processado isoladamente ou com a base completa.
        raiz = entrada.parent.parent if particao else entrada.parent
        tarefas.append((nome, ["--base", base, "--entrada", str(entrada), "--raiz", str(raiz), *comuns]))

    if not tarefas:
        raise ValueError("Ative pelo menos uma entrada na seção [entradas].")
    return tarefas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PASTA / "config.txt")
    opcoes = parser.parse_args()
    try:
        tarefas = ler_configuracao(opcoes.config.resolve())
    except (OSError, ValueError, KeyError, configparser.Error) as erro:
        parser.error(str(erro))

    for nome, argumentos in tarefas:
        print(f"\nProcessando {nome}", flush=True)
        resultado = subprocess.run([sys.executable, str(PASTA / "main.py"), *argumentos])
        if resultado.returncode:
            return resultado.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
