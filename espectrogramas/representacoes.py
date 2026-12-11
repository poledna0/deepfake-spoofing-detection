"""Representações tempo-frequência para os áudios do ASVspoof."""

from dataclasses import dataclass
from functools import lru_cache

import librosa
import numpy as np
from scipy.signal import get_window


TAXA = 16_000
TIPOS = ("stft", "logmel", "cqt", "loglfb", "group_delay", "fase", "vqt")


@dataclass(frozen=True)
class Janela:
    fft: int
    tamanho: int
    passo: int
    tipo: str


JANELA_PA = Janela(2048, 800, 320, "hamming")
JANELA_LA_DF = Janela(1024, 400, 160, "hann")
JANELA_MEL = Janela(1024, 512, 128, "hann")
JANELA_LFB = Janela(1024, 480, 320, "hann")
JANELAS = {
    "2019-pa": JANELA_PA,
    "2019-pa-real": JANELA_PA,
    "2021-pa": JANELA_PA,
    "2021-la": JANELA_LA_DF,
    "2021-df": JANELA_LA_DF,
}


def stft(audio, janela, pesos=None):
    quadros = 1 + len(audio) // janela.passo
    if len(audio) < janela.fft:
        audio = np.pad(audio, (0, janela.fft - len(audio)))
    espectro = librosa.stft(
        audio,
        n_fft=janela.fft,
        win_length=janela.tamanho,
        hop_length=janela.passo,
        window=janela.tipo if pesos is None else pesos,
    )
    return espectro[:, :quadros]


def log_potencia(potencia):
    # Usa o pico da representação como referência e mapeia o silêncio para zero.
    pico = float(potencia.max())
    if pico == 0:
        return np.zeros_like(potencia)
    relativo = np.maximum(potencia / pico, 1e-8)
    return (10 * np.log10(relativo) + 80) / 80


@lru_cache(maxsize=1)
def banco_linear():
    frequencias = librosa.fft_frequencies(sr=TAXA, n_fft=JANELA_LFB.fft)
    bordas = np.linspace(0, TAXA / 2, 62)
    centros = bordas[1:-1, None]
    largura = bordas[1] - bordas[0]
    return np.maximum(1 - np.abs(frequencias - centros) / largura, 0).astype(np.float32)


def atraso_de_grupo(audio, espectro, potencia, janela):
    tempo = np.arange(janela.tamanho) - (janela.tamanho - 1) / 2
    pesos = (get_window(janela.tipo, janela.tamanho) * tempo).astype(np.float32)
    ponderado = stft(audio, janela, pesos)
    piso = max(float(potencia.max()) * 1e-8, np.finfo(np.float32).tiny)
    atraso = (espectro.conj() * ponderado).real / np.maximum(potencia, piso)
    return (np.clip(atraso / (janela.tamanho / 2), -1, 1) + 1) / 2


def espectro_q(audio, tipo):
    passo = 128
    quadros = 1 + len(audio) // passo
    # As oitavas mais baixas precisam de janelas longas, inclusive em FLACs curtos.
    sinal = np.pad(audio, (0, max(0, 8192 - len(audio))))
    if tipo == "cqt":
        espectro = librosa.cqt(
            sinal, sr=TAXA, hop_length=passo, fmin=62.5, n_bins=84, bins_per_octave=12
        )
    else:
        espectro = librosa.vqt(
            sinal, sr=TAXA, hop_length=passo, fmin=122, n_bins=96,
            bins_per_octave=16, gamma=None,
        )
    return log_potencia(np.abs(espectro[:, :quadros]) ** 2)


def gerar_representacoes(audio, base, tipos):
    if {"stft", "group_delay", "fase"}.intersection(tipos):
        janela = JANELAS[base]
        espectro = stft(audio, janela)
        potencia = np.abs(espectro) ** 2
        if "stft" in tipos:
            yield "stft", log_potencia(potencia)
        if "group_delay" in tipos:
            yield "group_delay", atraso_de_grupo(audio, espectro, potencia, janela)
        if "fase" in tipos:
            fase = np.where(potencia > potencia.max() * 1e-8, np.angle(espectro), 0)
            yield "fase", (fase + np.pi) / (2 * np.pi)

    if "logmel" in tipos:
        potencia = np.abs(stft(audio, JANELA_MEL)) ** 2
        mel = librosa.feature.melspectrogram(
            S=potencia, sr=TAXA, n_fft=JANELA_MEL.fft, n_mels=80, fmax=TAXA / 2
        )
        yield "logmel", log_potencia(mel)

    if "loglfb" in tipos:
        potencia = np.abs(stft(audio, JANELA_LFB)) ** 2
        yield "loglfb", log_potencia(banco_linear() @ potencia)

    for tipo in ("cqt", "vqt"):
        if tipo in tipos:
            yield tipo, espectro_q(audio, tipo)
