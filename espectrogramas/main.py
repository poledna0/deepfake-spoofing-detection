"""Conversão em lote de FLAC para imagens de espectrogramas."""

import argparse
import os
import shutil
import subprocess
import sys
from functools import partial
from itertools import chain
from multiprocessing import Pool
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import librosa
import numpy as np
import soundfile as sf
from matplotlib import colormaps
from PIL import Image
from tqdm import tqdm

from representacoes import BASES, TAXA, TIPOS, gerar_representacoes


PALETA = colormaps["magma"](np.linspace(0, 1, 256), bytes=True)[:, :3].tobytes()
TAMANHO_PADRAO = (224, 224)


def inteiro_positivo(valor):
    numero = int(valor)
    if numero < 1:
        raise argparse.ArgumentTypeError("informe um inteiro maior que zero")
    return numero


def decodificar_com_ffmpeg(caminho):
    comando = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-i", str(caminho),
        "-map", "0:a:0", "-ac", "1", "-ar", str(TAXA), "-f", "f32le", "pipe:1",
    ]
    resultado = subprocess.run(comando, capture_output=True)
    if resultado.returncode:
        mensagem = resultado.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"decodificação com FFmpeg falhou: {mensagem}")
    return np.frombuffer(resultado.stdout, dtype="<f4")


def carregar_audio(caminho):
    try:
        audio, taxa_original = sf.read(caminho, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
    except sf.LibsndfileError as erro:
        try:
            audio = decodificar_com_ffmpeg(caminho)
        except FileNotFoundError:
            raise RuntimeError(f"{erro} Disponibilize o FFmpeg no PATH para tentar a leitura.") from erro
        taxa_original = TAXA

    if not audio.size:
        raise ValueError("áudio vazio")
    if taxa_original != TAXA:
        audio = librosa.resample(audio, orig_sr=taxa_original, target_sr=TAXA)
    return audio


def salvar_imagem(matriz, destino, tamanho):
    pixels = matriz_uint8(matriz, tamanho)
    imagem = Image.fromarray(pixels[::-1])
    imagem.putpalette(PALETA)

    destino.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destino.parent, suffix=".tmp", delete=False) as arquivo:
        temporario = Path(arquivo.name)
    try:
        if destino.suffix == ".jpg":
            imagem.convert("RGB").save(temporario, format="JPEG", quality=95, subsampling=0)
        else:
            imagem.save(temporario, format="PNG")
        temporario.replace(destino)
    finally:
        temporario.unlink(missing_ok=True)


def matriz_uint8(matriz, tamanho=None, limite=None):
    pixels = np.rint(np.clip(matriz, 0, 1) * 255).astype(np.uint8)
    if limite:
        altura, largura = pixels.shape
        tamanho = (min(largura, limite[0]), min(altura, limite[1]))
    if tamanho and tuple(tamanho) != (pixels.shape[1], pixels.shape[0]):
        pixels = np.asarray(Image.fromarray(pixels).resize(tamanho, Image.Resampling.NEAREST))
    return pixels


def converter_npz(caminho, raiz, opcoes):
    destino = opcoes.saida / "npz" / opcoes.base / caminho.relative_to(raiz).with_suffix(".npz")
    try:
        matrizes = {}
        if destino.is_file() and not (opcoes.sobrescrever and set(opcoes.tipos) == set(TIPOS)):
            with np.load(destino, allow_pickle=False) as arquivo:
                if not opcoes.sobrescrever and set(opcoes.tipos).issubset(arquivo.files):
                    return 0, len(opcoes.tipos), None
                matrizes = {tipo: arquivo[tipo] for tipo in arquivo.files}

        pendentes = [tipo for tipo in opcoes.tipos if opcoes.sobrescrever or tipo not in matrizes]
        audio = carregar_audio(caminho)
        for tipo, matriz in gerar_representacoes(audio, pendentes):
            matrizes[tipo] = matriz_uint8(matriz, opcoes.tamanho, opcoes.limite)

        destino.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=destino.parent, suffix=".tmp", delete=False) as arquivo:
            temporario = Path(arquivo.name)
        try:
            with temporario.open("wb") as arquivo:
                np.savez_compressed(arquivo, **matrizes)
            temporario.replace(destino)
        finally:
            temporario.unlink(missing_ok=True)
        return len(pendentes), len(opcoes.tipos) - len(pendentes), None
    except (OSError, RuntimeError, ValueError, EOFError, BadZipFile) as erro:
        return 0, 0, f"{caminho} -> {erro}"


def converter(caminho, raiz, opcoes):
    if opcoes.formato == "npz":
        return converter_npz(caminho, raiz, opcoes)

    relativo = caminho.relative_to(raiz).with_suffix(f".{opcoes.formato}")
    destinos = {tipo: opcoes.saida / tipo / opcoes.base / relativo for tipo in opcoes.tipos}

    gravadas = 0
    puladas = 0
    try:
        pendentes = {
            tipo: destino for tipo, destino in destinos.items()
            if opcoes.sobrescrever or not destino.is_file()
        }
        puladas = len(destinos) - len(pendentes)
        if pendentes:
            audio = carregar_audio(caminho)
            for tipo, matriz in gerar_representacoes(audio, pendentes):
                salvar_imagem(matriz, pendentes[tipo], opcoes.tamanho)
                gravadas += 1
    except (OSError, RuntimeError, ValueError) as erro:
        return gravadas, puladas, f"{caminho} -> {erro}"
    return gravadas, puladas, None


def exportar_exemplo_npz(caminho, raiz, opcoes):
    relativo = caminho.relative_to(raiz)
    origem = opcoes.saida / "npz" / opcoes.base / relativo.with_suffix(".npz")
    pasta = opcoes.saida / "ex" / opcoes.base / relativo.parent
    with np.load(origem, allow_pickle=False) as arquivo:
        for tipo in opcoes.tipos:
            destino = pasta / f"{relativo.stem}_{tipo}.png"
            salvar_imagem(arquivo[tipo].astype(np.float32) / 255, destino, tamanho=None)
    print(f"Exemplo PNG de {relativo.stem}: {pasta}", flush=True)


def converter_com_origem(caminho, raiz, opcoes):
    return caminho, converter(caminho, raiz, opcoes)


def informar_erro(erro):
    tqdm.write(f"Erro em {erro}", file=sys.stderr)


def listar_audios(entrada, erros):
    if entrada.is_file():
        yield entrada
        return

    def falha_na_leitura(erro):
        erros.append(erro)
        informar_erro(erro)

    for pasta, _, arquivos in os.walk(entrada, onerror=falha_na_leitura):
        for nome in arquivos:
            if Path(nome).suffix.lower() == ".flac":
                yield Path(pasta) / nome


def processar_resultados(resultados, opcoes, raiz):
    gravadas = puladas = falhas = 0
    exemplo_pendente = opcoes.formato == "npz"
    with tqdm(resultados, unit="áudio") as progresso:
        for total, (caminho, (novas, existentes, erro)) in enumerate(progresso, 1):
            gravadas += novas
            puladas += existentes
            if erro:
                falhas += 1
                informar_erro(erro)
            elif exemplo_pendente:
                try:
                    exportar_exemplo_npz(caminho, raiz, opcoes)
                    exemplo_pendente = False
                except (OSError, RuntimeError, ValueError, EOFError, BadZipFile) as falha:
                    falhas += 1
                    informar_erro(f"exemplo de {caminho} -> {falha}")
            if opcoes.espaco_minimo_gb and total % 256 == 0:
                livre = shutil.disk_usage(opcoes.saida).free
                if livre < opcoes.espaco_minimo_gb * 10**9:
                    informar_erro("espaço disponível abaixo do mínimo configurado")
                    return gravadas, puladas, falhas + 1
    return gravadas, puladas, falhas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", choices=BASES, required=True, help="Base PA do ASVspoof.")
    parser.add_argument("--entrada", type=Path, required=True, help="Raiz dos dados ou um FLAC.")
    parser.add_argument("--raiz", type=Path, help="Raiz usada para preservar os caminhos relativos da base.")
    parser.add_argument("--saida", type=Path, required=True, help="Raiz das imagens.")
    parser.add_argument("--tipos", nargs="+", choices=TIPOS, default=TIPOS, help="Padrão: todos.")
    parser.add_argument("--formato", choices=("png", "jpg", "npz"), default="png", help="Padrão: PNG.")
    tamanho = parser.add_mutually_exclusive_group()
    tamanho.add_argument("--tamanho", nargs=2, type=inteiro_positivo, metavar=("LARGURA", "ALTURA"), help="Dimensão fixa. Padrão: 224 × 224.")
    tamanho.add_argument("--nativo", action="store_true", help="Mantém as dimensões originais das matrizes.")
    tamanho.add_argument("--limite", nargs=2, type=inteiro_positivo, metavar=("LARGURA", "ALTURA"), help="NPZ: limita cada dimensão sem ampliar matrizes pequenas.")
    parser.add_argument("--espaco-minimo-gb", type=inteiro_positivo, help="Interrompe o lote se o espaço livre ficar abaixo deste valor em GB.")
    parser.add_argument("--trabalhadores", type=inteiro_positivo, default=1, help="Processos em paralelo.")
    parser.add_argument("--sobrescrever", action="store_true", help="Refaz imagens existentes.")
    opcoes = parser.parse_args()
    opcoes.entrada = opcoes.entrada.resolve()
    opcoes.saida = opcoes.saida.resolve()
    if opcoes.tamanho is None and not opcoes.nativo and opcoes.limite is None:
        opcoes.tamanho = TAMANHO_PADRAO
    if opcoes.limite and opcoes.formato != "npz":
        parser.error("--limite é exclusivo do formato NPZ")

    if not opcoes.entrada.is_dir() and not (
        opcoes.entrada.is_file() and opcoes.entrada.suffix.lower() == ".flac"
    ):
        parser.error("--entrada deve ser um diretório existente ou um arquivo FLAC")
    if opcoes.saida.is_relative_to(opcoes.entrada):
        parser.error("--saida deve ficar fora de --entrada")
    if opcoes.saida.exists() and not opcoes.saida.is_dir():
        parser.error("--saida deve ser um diretório")
    raiz = opcoes.raiz.resolve() if opcoes.raiz else (
        opcoes.entrada if opcoes.entrada.is_dir() else opcoes.entrada.parent
    )
    if not raiz.is_dir() or not opcoes.entrada.is_relative_to(raiz):
        parser.error("--raiz deve ser um diretório que contém --entrada")
    if opcoes.espaco_minimo_gb:
        opcoes.saida.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(opcoes.saida).free < opcoes.espaco_minimo_gb * 10**9:
            parser.error("espaço livre abaixo do mínimo configurado")

    erros = []
    audios = listar_audios(opcoes.entrada, erros)
    primeiro = next(audios, None)
    if primeiro is None:
        parser.error("nenhum FLAC encontrado na entrada")
    audios = chain((primeiro,), audios)

    tarefa = partial(converter_com_origem, raiz=raiz, opcoes=opcoes)
    if opcoes.trabalhadores == 1:
        gravadas, puladas, falhas = processar_resultados(map(tarefa, audios), opcoes, raiz)
    else:
        with Pool(opcoes.trabalhadores) as pool:
            resultados = pool.imap_unordered(tarefa, audios, chunksize=16)
            gravadas, puladas, falhas = processar_resultados(resultados, opcoes, raiz)

    falhas += len(erros)
    print(f"Representações gravadas: {gravadas} | Representações existentes: {puladas} | Falhas: {falhas}")
    return int(falhas > 0)


if __name__ == "__main__":
    raise SystemExit(main())
