"""Conversão em lote de FLAC para imagens de espectrogramas."""

import argparse
import os
import subprocess
import sys
from functools import lru_cache, partial
from itertools import chain
from multiprocessing import Pool
from pathlib import Path
from tempfile import NamedTemporaryFile

import librosa
import numpy as np
import soundfile as sf
from matplotlib import colormaps
from PIL import Image
from tqdm import tqdm

from representacoes import JANELAS, TAXA, TIPOS, gerar_representacoes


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


@lru_cache(maxsize=2)
def paleta(nome):
    cores = colormaps[nome](np.linspace(0, 1, 256), bytes=True)
    return cores[:, :3].tobytes()


def salvar_imagem(matriz, tipo, destino, tamanho):
    pixels = np.rint(np.clip(matriz[::-1], 0, 1) * 255).astype(np.uint8)
    imagem = Image.fromarray(pixels)
    if tamanho:
        imagem = imagem.resize(tamanho, Image.Resampling.NEAREST)
    imagem.putpalette(paleta("twilight" if tipo == "fase" else "magma"))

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


def converter(caminho, raiz, opcoes):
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
            for tipo, matriz in gerar_representacoes(audio, opcoes.base, pendentes):
                salvar_imagem(matriz, tipo, pendentes[tipo], opcoes.tamanho)
                gravadas += 1
    except (OSError, RuntimeError, ValueError) as erro:
        return gravadas, puladas, f"{caminho} -> {erro}"
    return gravadas, puladas, None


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


def processar_resultados(resultados):
    gravadas = puladas = falhas = 0
    with tqdm(resultados, unit="áudio") as progresso:
        for novas, existentes, erro in progresso:
            gravadas += novas
            puladas += existentes
            if erro:
                falhas += 1
                informar_erro(erro)
    return gravadas, puladas, falhas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", choices=JANELAS, required=True, help="Perfil do ASVspoof.")
    parser.add_argument("--entrada", type=Path, required=True, help="Raiz dos dados ou um FLAC.")
    parser.add_argument("--saida", type=Path, required=True, help="Raiz das imagens.")
    parser.add_argument("--tipos", nargs="+", choices=TIPOS, default=TIPOS, help="Padrão: todos.")
    parser.add_argument("--formato", choices=("png", "jpg"), default="png", help="Padrão: PNG.")
    parser.add_argument("--tamanho", nargs=2, type=inteiro_positivo, metavar=("LARGURA", "ALTURA"))
    parser.add_argument("--trabalhadores", type=inteiro_positivo, default=1, help="Processos em paralelo.")
    parser.add_argument("--sobrescrever", action="store_true", help="Refaz imagens existentes.")
    opcoes = parser.parse_args()
    opcoes.entrada = opcoes.entrada.resolve()
    opcoes.saida = opcoes.saida.resolve()

    if not opcoes.entrada.is_dir() and not (
        opcoes.entrada.is_file() and opcoes.entrada.suffix.lower() == ".flac"
    ):
        parser.error("--entrada deve ser um diretório existente ou um arquivo FLAC")
    if opcoes.saida.is_relative_to(opcoes.entrada):
        parser.error("--saida deve ficar fora de --entrada")
    if opcoes.saida.exists() and not opcoes.saida.is_dir():
        parser.error("--saida deve ser um diretório")

    erros = []
    audios = listar_audios(opcoes.entrada, erros)
    primeiro = next(audios, None)
    if primeiro is None:
        parser.error("nenhum FLAC encontrado na entrada")
    audios = chain((primeiro,), audios)

    raiz = opcoes.entrada if opcoes.entrada.is_dir() else opcoes.entrada.parent
    tarefa = partial(converter, raiz=raiz, opcoes=opcoes)
    if opcoes.trabalhadores == 1:
        gravadas, puladas, falhas = processar_resultados(map(tarefa, audios))
    else:
        with Pool(opcoes.trabalhadores) as pool:
            resultados = pool.imap_unordered(tarefa, audios, chunksize=16)
            gravadas, puladas, falhas = processar_resultados(resultados)

    falhas += len(erros)
    print(f"Imagens gravadas: {gravadas} | Imagens existentes: {puladas} | Falhas: {falhas}")
    return int(falhas > 0)


if __name__ == "__main__":
    raise SystemExit(main())
