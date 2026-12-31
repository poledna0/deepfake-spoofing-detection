"""Confere destinos locais dos links e contas das tabelas públicas de complementaridade."""

import csv
import re
from pathlib import Path

from experimentos.comum.caminhos import RAIZ_PROJETO


def verificar(raiz=RAIZ_PROJETO):
    arquivos = [raiz / "README.md"]
    for pasta in ("docs", "experimentos", "preparacao_dados", "espectrogramas"):
        arquivos.extend(p for p in (raiz / pasta).rglob("*.md") if "saida" not in p.parts
                        and p.name != "00-continuar-o-trabalho.md")
    for arquivo in arquivos:
        texto = arquivo.read_text(encoding="utf-8")
        if "\ufffd" in texto or re.search(r"\w\?\?\w", texto):
            raise ValueError(f"Confira a codificação UTF-8 de {arquivo}")
        for destino in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", texto):
            if "://" in destino or destino.startswith(("#", "mailto:")):
                continue
            caminho = destino.split("#")[0].split(' "')[0]
            if caminho and not (arquivo.parent / caminho).exists():
                raise ValueError(f"Link local ausente em {arquivo}: {destino}")
    base = raiz / "docs/resultados"
    with (base / "p1-complementaridade-semente42-modelos.csv").open(encoding="utf-8-sig") as f:
        modelos = {r["modelo"]: r for r in csv.DictReader(f)}
    vistos = set()
    with (base / "p1-complementaridade-semente42-pares.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            chave = (r["modelo_a"], r["modelo_b"], r["classe"])
            if chave in vistos or r["modelo_a"] == r["modelo_b"]:
                raise ValueError("Par duplicado ou inválido na tabela pública")
            vistos.add(chave)
            a, b = modelos[r["modelo_a"]], modelos[r["modelo_b"]]
            comuns, so_a, so_b, corretos = (int(r[c]) for c in
                                            ("erros_ambos", "erros_so_a", "erros_so_b", "ambos_corretos"))
            if min(comuns, so_a, so_b, corretos) < 0 or comuns + so_a + so_b + corretos != int(r["audios"]):
                raise ValueError("Contagens não particionam o conjunto de gravações")
            if comuns + so_a != int(r["erros_a"]) or comuns + so_b != int(r["erros_b"]):
                raise ValueError("Erros individuais divergem das interseções")
            if r["classe"] == "todos" and (int(r["erros_a"]) != int(a["erros"]) or
                                             int(r["erros_b"]) != int(b["erros"])):
                raise ValueError("Tabela de pares diverge da tabela individual")
            uniao = comuns + so_a + so_b
            if uniao and abs(float(r["jaccard_erros"]) - comuns / uniao) > 1e-12:
                raise ValueError("Jaccard não reproduz as contagens")
            if not uniao and r["jaccard_erros"] != "":
                raise ValueError("Jaccard indefinido precisa ficar vazio")
    esperados = {(a, b, classe) for a in modelos for b in modelos if a != b
                 for classe in ("todos", "bonafide", "spoof")}
    cobertos = vistos | {(b, a, c) for a, b, c in vistos}
    if cobertos != esperados:
        raise ValueError("Tabela pública não cobre todos os pares e classes")
    print(f"{len(arquivos)} documentos conferidos; {len(modelos)} modelos e {len(vistos)} linhas de pares consistentes.")
    print("Verificação local: não consulta URLs externas nem valida âncoras internas dos títulos.")


if __name__ == "__main__":
    verificar()
