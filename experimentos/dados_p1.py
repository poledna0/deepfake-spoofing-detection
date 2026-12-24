"""Conferência da rodada piloto de STFT antes de iniciar o TensorFlow."""

import csv
import random
import re
from pathlib import PurePosixPath

from preparacao_dados.analisar_condicoes import analisar
from preparacao_dados.dividir_condicoes import CONDICOES, grupo_acustico
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver


def ler_rodada(config, grupo, teste_rapido=False, semente=42):
    geral = ler_configuracao(config)["geral"]
    tamanho = tuple(map(int, geral.get("tamanho", "224 224").split()))
    if geral.get("formato", "npz") != "npz" or tamanho != (224, 224):
        raise ValueError("Esta rodada requer STFT em NPZ de 224 × 224")
    raiz = resolver(geral["espectrogramas"], config)
    pasta = resolver(geral["saida"], config) / "p1" / f"grupo_{grupo}"
    esperadas = {c for c in CONDICOES if grupo_acustico(c) != grupo}
    dados = {}
    locutores_treino = set()
    ids_treino = set()
    for parte, prefixo in (("train", "T"), ("dev", "D")):
        caminho = pasta / f"{parte}_2019.csv"
        resumo, ids, locutores = analisar(caminho, parte)
        contagens = (200, 1800) if parte == "train" else (200, 900)
        if {r[1] for r in resumo} != esperadas or any(r[2:4] != contagens for r in resumo):
            raise ValueError(f"{caminho}: condições ou contagens incompatíveis com a rodada piloto")
        if parte == "train":
            ids_treino, locutores_treino = ids, locutores
        elif ids & ids_treino or locutores & locutores_treino:
            raise ValueError("Gravações ou locutores compartilhados entre treino e desenvolvimento")

        registros = []
        with caminho.open(encoding="utf-8-sig", newline="") as arquivo:
            for linha in csv.DictReader(arquivo):
                identificador = linha["id"]
                audio = PurePosixPath(linha["flac"])
                if (audio.is_absolute() or ".." in audio.parts or "\\" in linha["flac"]
                        or ":" in linha["flac"] or audio.name != f"{identificador}.flac"):
                    raise ValueError(f"{caminho}: caminho FLAC incompatível com {identificador}")
                esperado = f"stft/2019-pa/ASVspoof2019_PA_{parte}/flac/{audio.with_suffix('.npz')}"
                if not re.fullmatch(f"PA_{prefixo}_[0-9]+", identificador) or linha["stft"] != esperado:
                    raise ValueError(f"{caminho}: caminho STFT incompatível com {identificador}")
                registro = {chave: linha[chave] for chave in
                            ("id", "stft", "locutor", "rotulo", "condicao_acustica", "ataque")}
                registro["classe"] = int(linha["classe"])
                registros.append(registro)

        if teste_rapido:
            sorteio = random.Random(semente)
            registros = [r for classe in (0, 1) for r in
                         sorteio.sample([r for r in registros if r["classe"] == classe], 8)]
        dados[parte] = registros
        genuinos = sum(r["classe"] == 0 for r in registros)
        print(f"{parte}: {len(registros)} áudios ({genuinos} genuínos, {len(registros)-genuinos} replays)")
    return raiz, pasta, dados
