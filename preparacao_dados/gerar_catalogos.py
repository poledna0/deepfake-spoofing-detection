"""Confere os protocolos CM, os FLACs e as representações e gera catálogos por partição."""

import argparse
import configparser
import csv
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile
from zlib import error as ErroCompressao

import numpy as np
from PIL import Image
from tqdm import tqdm

from espectrogramas.caminhos import caminho_relativo
from espectrogramas.representacoes import TIPOS


PARTICOES = {
    "train_2019": ("2019-pa", "train"),
    "dev_2019": ("2019-pa", "dev"),
    "eval_2019": ("2019-pa", "eval"),
    "eval_2021": ("2021-pa", "eval"),
}
COLUNAS_2019 = ("locutor", "id", "condicao_acustica", "ataque", "rotulo")
COLUNAS_2021 = (
    "locutor", "id", "sala_asv", "microfone_asv", "distancia_fonte_asv",
    "sala_atacante", "microfone_atacante", "dispositivo_replay",
    "distancia_atacante_locutor", "rotulo", "recorte", "subconjunto",
)
COLUNAS = (
    "base", "particao", "id", "locutor", "rotulo", "classe", "condicao_acustica",
    "tamanho_sala", "reverberacao", "distancia_fonte_asv", "ataque",
    "distancia_atacante_locutor", "qualidade_replay", "sala_asv", "microfone_asv",
    "sala_atacante", "microfone_atacante", "dispositivo_replay", "recorte",
    "subconjunto", "flac", *TIPOS,
)


def ler_configuracao(caminho):
    config = configparser.ConfigParser(interpolation=None)
    with caminho.open(encoding="utf-8-sig") as arquivo:
        config.read_file(arquivo)
    return config


def resolver(valor, config):
    return (config.parent / Path(valor).expanduser()).resolve()


def ler_protocolo(protocolo, base):
    colunas = COLUNAS_2019 if base == "2019-pa" else COLUNAS_2021
    registros = {}
    with protocolo.open(encoding="utf-8-sig") as arquivo:
        for numero, linha in enumerate(arquivo, 1):
            campos = linha.split()
            if not campos:
                continue
            if len(campos) != len(colunas):
                raise ValueError(f"{protocolo}:{numero}: esperado {len(colunas)} campos")
            registro = dict(zip(colunas, campos))
            identificador = registro["id"]
            if identificador in registros or registro["rotulo"] not in ("bonafide", "spoof"):
                raise ValueError(f"{protocolo}:{numero}: ID duplicado ou rótulo inválido: {identificador}")
            registro["classe"] = int(registro["rotulo"] == "spoof")
            if base == "2019-pa":
                condicao = registro["condicao_acustica"]
                if len(condicao) == 3 and all(c in "abc" for c in condicao):
                    registro["tamanho_sala"], registro["reverberacao"], registro["distancia_fonte_asv"] = condicao
                ataque = registro["ataque"]
                if len(ataque) == 2 and all(c in "ABC" for c in ataque):
                    registro["distancia_atacante_locutor"], registro["qualidade_replay"] = ataque
            registros[identificador] = registro
    if not registros:
        raise ValueError(f"Protocolo vazio: {protocolo}")
    return registros


def indexar_flacs(entrada):
    if not entrada.is_dir():
        raise ValueError(f"Pasta FLAC inexistente: {entrada}")
    audios = {}
    for arquivo in entrada.rglob("*.flac"):
        if arquivo.stem in audios:
            raise ValueError(f"ID de FLAC duplicado: {arquivo.stem}")
        audios[arquivo.stem] = arquivo
    return audios


def ler_npz(caminho, tipo, tamanho):
    """Lê a matriz inteira para verificar também o CRC do membro comprimido."""
    try:
        with ZipFile(caminho) as arquivo:
            membro = f"{tipo}.npy"
            if arquivo.namelist() != [membro]:
                raise ValueError(f"esperado somente {membro}, encontrado {arquivo.namelist()}")
            with arquivo.open(membro) as entrada:
                matriz = np.lib.format.read_array(entrada, allow_pickle=False)
        if matriz.shape != tamanho[::-1] or matriz.dtype != np.uint8:
            raise ValueError(f"esperada matriz uint8 {tamanho[::-1]}, encontrada {matriz.dtype} {matriz.shape}")
        return matriz
    except (OSError, ValueError, KeyError, EOFError, BadZipFile, ErroCompressao) as erro:
        raise ValueError(f"NPZ incompatível: {caminho} ({erro})") from erro


def validar_mapa(caminho, tipo, tamanho):
    if caminho.suffix == ".npz":
        ler_npz(caminho, tipo, tamanho)
    else:
        with Image.open(caminho) as imagem:
            if imagem.size != tamanho:
                raise ValueError(f"Dimensão incompatível: {caminho}")
            imagem.verify()


def gerar_particao(nome, entrada, protocolo, mapas, saida, formato, tamanho, amostras):
    base, particao = PARTICOES[nome]
    registros = ler_protocolo(protocolo, base)
    audios = indexar_flacs(entrada)
    faltantes = registros.keys() - audios.keys()
    extras = audios.keys() - registros.keys()
    destino = saida / f"{nome}.csv"
    relatorio = saida / f"{nome}_resumo.json"
    (saida / f"{nome}_sem_protocolo.txt").write_text("".join(f"{id_}\n" for id_ in sorted(extras)), encoding="utf-8")
    contagem = Counter()
    ids_amostra = set(random.Random(42).sample(list(registros), min(amostras, len(registros))))
    erros = 0
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=saida, delete=False) as temporario:
        temporario_path = Path(temporario.name)
        try:
            escritor = csv.DictWriter(temporario, fieldnames=COLUNAS)
            escritor.writeheader()
            with (saida / f"{nome}_falhas.txt").open("w", encoding="utf-8") as falhas:
                for identificador, registro in tqdm(registros.items(), desc=nome, unit="áudio"):
                    if identificador in faltantes:
                        falhas.write(f"FLAC faltante: {identificador}\n")
                        erros += 1
                        continue
                    audio = audios[identificador]
                    relativo = caminho_relativo(audio, entrada, base).with_suffix(f".{formato}")
                    linha = dict(registro, base=base, particao=particao, flac=audio.relative_to(entrada).as_posix())
                    for tipo in TIPOS:
                        mapa = Path(tipo) / base / relativo
                        linha[tipo] = mapa.as_posix()
                        caminho = mapas / mapa
                        try:
                            if not caminho.is_file() or caminho.stat().st_size == 0:
                                raise ValueError("arquivo ausente ou vazio")
                            if identificador in ids_amostra:
                                validar_mapa(caminho, tipo, tamanho)
                        except (OSError, ValueError, KeyError, EOFError, BadZipFile) as erro:
                            falhas.write(f"{identificador} {mapa}: {erro}\n")
                            erros += 1
                    escritor.writerow(linha)
                    condicao = registro.get("condicao_acustica", registro.get("sala_asv", ""))
                    contagem[condicao, registro.get("subconjunto", ""), registro.get("recorte", ""), registro["rotulo"]] += 1
            temporario.close()
            resumo = {
                "base": base, "particao": particao, "linhas_protocolo": len(registros),
                "protocolo": str(protocolo), "raiz_flac": str(entrada), "raiz_espectrogramas": str(mapas),
                "flacs": len(audios), "flacs_sem_protocolo": len(extras), "falhas": erros,
                "amostras_matrizes": len(ids_amostra),
                "classes": dict(Counter(registro["rotulo"] for registro in registros.values())),
                "contagem": [dict(condicao=c, subconjunto=s, recorte=r, rotulo=l, quantidade=n)
                             for (c, s, r, l), n in sorted(contagem.items())],
            }
            relatorio.write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
            if erros:
                raise ValueError(f"{nome}: {erros} falhas. Consulte {nome}_falhas.txt; CSV não publicado.")
            temporario_path.replace(destino)
        finally:
            temporario.close()
            temporario_path.unlink(missing_ok=True)
    print(f"{nome}: {len(registros)} registros CM, {len(extras)} FLACs sem linha CM. {destino}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.txt"))
    parser.add_argument("--particoes", nargs="+", choices=PARTICOES, default=list(PARTICOES))
    args = parser.parse_args()
    caminho = args.config.resolve()
    config = ler_configuracao(caminho)
    geral = config["geral"]
    mapas = resolver(geral["espectrogramas"], caminho)
    saida = resolver(geral["saida"], caminho)
    formato = geral.get("formato", "npz")
    tamanho = tuple(map(int, geral.get("tamanho", "224 224").split()))
    amostras = geral.getint("amostras_validacao", 10)
    if formato not in ("npz", "png", "jpg") or len(tamanho) != 2 or min(tamanho) < 1 or amostras < 1:
        parser.error("Formato, tamanho ou amostras de validação inválidos")
    if not mapas.is_dir():
        parser.error(f"Raiz dos espectrogramas inexistente: {mapas}")
    saida.mkdir(parents=True, exist_ok=True)
    for nome in args.particoes:
        secao = config[nome]
        gerar_particao(nome, resolver(secao["flac"], caminho), resolver(secao["protocolo"], caminho),
                      mapas, saida, formato, tamanho, amostras)


if __name__ == "__main__":
    main()
