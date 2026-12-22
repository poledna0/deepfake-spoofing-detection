"""Organização dos arquivos por tipo, edição e partição oficial."""

from pathlib import Path


PARTICAO_2021 = "ASVspoof2021_PA_eval"
PARTICOES = {
    "2019-pa": {"ASVspoof2019_PA_train", "ASVspoof2019_PA_dev", "ASVspoof2019_PA_eval"},
    "2021-pa": {PARTICAO_2021},
}


def caminho_relativo(caminho, raiz, base):
    relativo = caminho.relative_to(raiz)
    particoes = PARTICOES.get(base, ())
    for pasta in caminho.parents:
        if pasta.name in particoes:
            return Path(pasta.name) / caminho.relative_to(pasta)

    if base == "2021-pa":
        for pasta in caminho.parents:
            if pasta.name.lower() == "flac":
                return Path(PARTICAO_2021, "flac") / caminho.relative_to(pasta)
        return Path(PARTICAO_2021, "flac") / relativo
    return relativo
