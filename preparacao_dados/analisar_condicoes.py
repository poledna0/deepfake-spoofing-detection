"""Resume as condições acústicas de 2019 antes da seleção de especialistas."""

import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from preparacao_dados.gerar_catalogos import PARTICOES, ler_configuracao, resolver


ATAQUES = tuple(a + b for a, b in product("ABC", repeat=2))


def analisar(catalogo, particao):
    ids = set()
    locutores = defaultdict(set)
    classes = defaultdict(Counter)
    ataques = defaultdict(Counter)
    with catalogo.open(encoding="utf-8-sig", newline="") as arquivo:
        leitor = csv.DictReader(arquivo)
        for linha in leitor:
            identificador = linha["id"]
            rotulo = linha["rotulo"]
            condicao = linha["condicao_acustica"]
            if (linha["base"], linha["particao"]) != ("2019-pa", particao):
                raise ValueError(f"{catalogo}:{leitor.line_num}: base ou partição incorreta")
            if not identificador or identificador in ids or not linha["locutor"]:
                raise ValueError(f"{catalogo}:{leitor.line_num}: ID duplicado ou identificação vazia")
            if rotulo not in ("bonafide", "spoof") or linha["classe"] != str(int(rotulo == "spoof")):
                raise ValueError(f"{catalogo}:{leitor.line_num}: rótulo e classe incompatíveis")
            if len(condicao) != 3 or any(letra not in "abc" for letra in condicao):
                raise ValueError(f"{catalogo}:{leitor.line_num}: condição inválida: {condicao}")
            ids.add(identificador)
            locutores[condicao].add(linha["locutor"])
            classes[condicao][rotulo] += 1
            if rotulo == "spoof":
                if linha["ataque"] not in ATAQUES:
                    raise ValueError(f"{catalogo}:{leitor.line_num}: código de replay inválido")
                ataques[condicao][linha["ataque"]] += 1

    if not ids:
        raise ValueError(f"Catálogo vazio: {catalogo}")
    linhas = []
    for condicao, quantidades in sorted(classes.items()):
        genuinos, replays = quantidades["bonafide"], quantidades["spoof"]
        linhas.append((particao, condicao, genuinos, replays, genuinos + replays,
                       len(locutores[condicao]), *(ataques[condicao][codigo] for codigo in ATAQUES)))
    return linhas, ids, set().union(*locutores.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.txt"))
    config = parser.parse_args().config.resolve()
    saida = resolver(ler_configuracao(config)["geral"]["saida"], config)
    linhas = []
    grupos = {}
    for nome, (base, particao) in PARTICOES.items():
        if base != "2019-pa":
            continue
        resumo, ids, locutores = analisar(saida / f"{nome}.csv", particao)
        grupos[particao] = (ids, locutores)
        linhas.extend(resumo)
        print(f"{nome}: {len(ids)} gravações, {len(locutores)} locutores, {len(resumo)} condições")

    for a, b in combinations(grupos, 2):
        ids_a, locutores_a = grupos[a]
        ids_b, locutores_b = grupos[b]
        print(f"{a} × {b}: {len(ids_a & ids_b)} IDs e {len(locutores_a & locutores_b)} locutores em comum")
    destino = saida / "condicoes_2019.csv"
    with destino.open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(("particao", "condicao_acustica", "bonafide", "spoof", "total", "locutores", *ATAQUES))
        escritor.writerows(linhas)
    print(destino)


if __name__ == "__main__":
    main()
