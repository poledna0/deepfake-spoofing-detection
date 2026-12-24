"""Gera os CSVs de uma rodada de generalização acústica da P1 no PA 2019."""

import argparse
import csv
from collections import Counter
from contextlib import ExitStack
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

from preparacao_dados.analisar_condicoes import analisar
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver


CONDICOES = {"".join(c) for c in product("abc", repeat=3)}
PARTES = ("train", "dev", "eval")


def grupo_acustico(codigo):
    return sum("abc".index(letra) for letra in codigo) % 3


def conferir_origens(raiz):
    grupos = {}
    for parte in PARTES:
        caminho = raiz / f"{parte}_2019.csv"
        resumo, ids, locutores = analisar(caminho, parte)
        if {linha[1] for linha in resumo} != CONDICOES:
            raise ValueError(f"{caminho}: esperadas as 27 condições de 2019")
        if any(not linha[2] or not linha[3] for linha in resumo):
            raise ValueError(f"{caminho}: alguma condição tem apenas uma classe")
        grupos[parte] = ids, locutores
    for a, b in combinations(PARTES, 2):
        ids_a, locutores_a = grupos[a]
        ids_b, locutores_b = grupos[b]
        if ids_a & ids_b or locutores_a & locutores_b:
            raise ValueError(f"{a} e {b}: há IDs ou locutores em comum")


def dividir(raiz, grupo):
    if grupo not in range(3):
        raise ValueError("O grupo reservado deve ser 0, 1 ou 2")
    conferir_origens(raiz)
    reservadas = {codigo for codigo in CONDICOES if grupo_acustico(codigo) == grupo}
    destino = raiz / "p1" / f"grupo_{grupo}"
    destino.parent.mkdir(parents=True, exist_ok=True)
    contagens = Counter()
    with TemporaryDirectory(dir=destino.parent) as pasta:
        temporaria = Path(pasta)
        for parte in PARTES:
            origem = raiz / f"{parte}_2019.csv"
            nome = origem.name if parte != "eval" else "eval_2019_vistas.csv"
            with origem.open(encoding="utf-8-sig", newline="") as entrada, ExitStack() as arquivos:
                leitor = csv.reader(entrada)
                cabecalho = next(leitor)
                coluna = cabecalho.index("condicao_acustica")
                destinos = {False: nome}
                if parte == "eval":
                    destinos[True] = "eval_2019_ineditas.csv"
                escritores = {}
                for reservada, nome_csv in destinos.items():
                    caminho = temporaria / nome_csv
                    arquivo = arquivos.enter_context(caminho.open("w", encoding="utf-8", newline=""))
                    escritores[reservada] = csv.writer(arquivo)
                    escritores[reservada].writerow(cabecalho)
                for linha in leitor:
                    reservada = linha[coluna] in reservadas
                    if reservada in escritores:
                        escritores[reservada].writerow(linha)
                        contagens[destinos[reservada]] += 1
        destino.mkdir(exist_ok=True)
        for arquivo in temporaria.iterdir():
            arquivo.replace(destino / arquivo.name)
    print("Condições reservadas:", ", ".join(sorted(reservadas)))
    for nome, total in contagens.items():
        print(f"{nome}: {total}")
    print(destino)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.txt"))
    parser.add_argument("--grupo", type=int, choices=range(3), required=True)
    args = parser.parse_args()
    config = args.config.resolve()
    raiz = resolver(ler_configuracao(config)["geral"]["saida"], config)
    dividir(raiz, args.grupo)


if __name__ == "__main__":
    main()
