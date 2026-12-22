"""Monta o catálogo do PA 2021 a partir das chaves oficiais e dos FLACs."""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

from caminhos import caminho_relativo
from representacoes import TIPOS


COLUNAS = (
    "locutor", "id", "sala_asv", "microfone_asv", "distancia_fonte_asv",
    "sala_atacante", "microfone_atacante", "dispositivo_replay", "distancia_atacante_locutor",
    "rotulo", "recorte", "subconjunto",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entrada", type=Path, required=True)
    parser.add_argument("--protocolo", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True, help="Raiz dos espectrogramas.")
    parser.add_argument("--formato", choices=("png", "jpg", "npz"), default="npz")
    opcoes = parser.parse_args()
    entrada = opcoes.entrada.resolve()
    raiz = entrada.parent if entrada.name.lower() == "flac" else entrada
    saida = opcoes.saida.resolve()

    audios = {}
    for arquivo in entrada.rglob("*.flac"):
        if arquivo.stem in audios:
            raise ValueError(f"Identificador de áudio duplicado: {arquivo.stem}")
        audios[arquivo.stem] = arquivo.relative_to(raiz)

    ids = set()
    contagem = Counter()
    with opcoes.protocolo.open(encoding="utf-8") as protocolo:
        for linha in protocolo:
            campos = linha.split()
            if len(campos) != len(COLUNAS):
                raise ValueError(f"Linha de protocolo inválida: {linha.strip()}")
            identificador = campos[1]
            if identificador in ids:
                raise ValueError(f"Identificador duplicado no protocolo: {identificador}")
            ids.add(identificador)
            contagem[campos[-1], campos[-3]] += 1

    faltantes = ids - audios.keys()
    extras = audios.keys() - ids
    if faltantes or extras:
        raise ValueError(f"Áudios faltantes: {len(faltantes)} | Áudios extras: {len(extras)}")
    if not ids:
        raise ValueError("Protocolo vazio")

    saida.mkdir(parents=True, exist_ok=True)
    destino = saida / "catalogo.csv"
    temporario = saida / "catalogo.csv.tmp"
    try:
        with opcoes.protocolo.open(encoding="utf-8") as protocolo, temporario.open("w", encoding="utf-8", newline="") as arquivo:
            escritor = csv.writer(arquivo)
            escritor.writerow((*COLUNAS, "flac", *TIPOS))
            for linha in protocolo:
                campos = linha.split()
                relativo = audios[campos[1]]
                flac = Path(os.path.relpath(raiz / relativo, saida)).as_posix()
                mapa_relativo = caminho_relativo(raiz / relativo, raiz, "2021-pa")
                mapas = [
                    (Path(tipo) / "2021-pa" / mapa_relativo.with_suffix(f".{opcoes.formato}")).as_posix()
                    for tipo in TIPOS
                ]
                escritor.writerow((*campos, flac, *mapas))
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)

    print(f"{len(ids)} áudios conferidos com o protocolo oficial.")
    for (subconjunto, rotulo), quantidade in sorted(contagem.items()):
        print(subconjunto, rotulo, quantidade)
    print(destino)


if __name__ == "__main__":
    main()
