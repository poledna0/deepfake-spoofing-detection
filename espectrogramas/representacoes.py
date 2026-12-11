"""Representações tempo-frequência para os áudios do ASVspoof."""

from dataclasses import dataclass
from functools import lru_cache

import librosa
import numpy as np
from scipy.fft import rfft
from scipy.signal import get_window
from scipy.signal.windows import dpss


TAXA = 16_000
BASES = ("2019-pa-real", "2021-pa", "2019-pa")
TIPOS = ("stft", "stft_alta", "multitaper", "lpc", "group_delay", "logmel", "cqt")


@dataclass(frozen=True)
class Janela:
    fft: int
    tamanho: int
    passo: int
    tipo: str


JANELA_STFT = Janela(2048, 800, 320, "hamming")
JANELA_MEL = Janela(1024, 1024, 128, "hann")
JANELA_LPC = Janela(1024, 512, 160, "hann")
FREQUENCIA_CORTE = 4_000
ORDEM_LPC = 20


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
def janelas_multitaper():
    return dpss(JANELA_STFT.tamanho, NW=2.5, Kmax=4, sym=False, norm=2).astype(np.float32)


def espectro_multitaper(audio):
    janelas = janelas_multitaper()
    potencias = (np.abs(stft(audio, JANELA_STFT, pesos)) ** 2 for pesos in janelas)
    return log_potencia(sum(potencias) / len(janelas))


def espectro_lpc(audio):
    janela = JANELA_LPC
    sinal = np.pad(audio, janela.tamanho // 2)
    quadros = np.lib.stride_tricks.sliding_window_view(sinal, janela.tamanho)[::janela.passo]
    quadros = quadros * get_window(janela.tipo, janela.tamanho)
    coeficientes = librosa.lpc(quadros, order=ORDEM_LPC)

    # O numerador da envoltória é a potência do erro de predição de cada quadro.
    amostras = np.lib.stride_tricks.sliding_window_view(quadros, ORDEM_LPC + 1, axis=-1)
    residuos = np.einsum("ftl,fl->ft", amostras, coeficientes[:, ::-1])
    variancia = np.mean(residuos ** 2, axis=-1)
    denominador = np.abs(rfft(coeficientes, n=janela.fft, axis=-1)) ** 2
    potencia = variancia[:, None] / np.maximum(denominador, np.finfo(denominador.dtype).eps)
    return log_potencia(potencia.T)


def atraso_de_grupo(audio, espectro, potencia, janela):
    tempo = np.arange(janela.tamanho) - (janela.tamanho - 1) / 2
    pesos = (get_window(janela.tipo, janela.tamanho) * tempo).astype(np.float32)
    ponderado = stft(audio, janela, pesos)
    piso = max(float(potencia.max()) * 1e-8, np.finfo(np.float32).tiny)
    atraso = (espectro.conj() * ponderado).real / np.maximum(potencia, piso)
    return (np.clip(atraso / (janela.tamanho / 2), -1, 1) + 1) / 2


def espectro_cqt(audio):
    passo = 128
    quadros = 1 + len(audio) // passo
    # As oitavas mais baixas precisam de janelas longas, inclusive em FLACs curtos.
    sinal = np.pad(audio, (0, max(0, 8192 - len(audio))))
    espectro = librosa.cqt(
        sinal, sr=TAXA, hop_length=passo, fmin=62.5, n_bins=84, bins_per_octave=12
    )
    return log_potencia(np.abs(espectro[:, :quadros]) ** 2)


def gerar_representacoes(audio, tipos):
    if {"stft", "stft_alta", "group_delay"}.intersection(tipos):
        espectro = stft(audio, JANELA_STFT)
        potencia = np.abs(espectro) ** 2
        if "stft" in tipos or "stft_alta" in tipos:
            mapa = log_potencia(potencia)
            if "stft" in tipos:
                yield "stft", mapa
            if "stft_alta" in tipos:
                bin_inicial = FREQUENCIA_CORTE * JANELA_STFT.fft // TAXA
                yield "stft_alta", mapa[bin_inicial:]
        if "group_delay" in tipos:
            yield "group_delay", atraso_de_grupo(audio, espectro, potencia, JANELA_STFT)

    if "multitaper" in tipos:
        yield "multitaper", espectro_multitaper(audio)

    if "lpc" in tipos:
        yield "lpc", espectro_lpc(audio)

    if "logmel" in tipos:
        potencia = np.abs(stft(audio, JANELA_MEL)) ** 2
        mel = librosa.feature.melspectrogram(
            S=potencia, sr=TAXA, n_fft=JANELA_MEL.fft, n_mels=40, fmax=TAXA / 2
        )
        yield "logmel", log_potencia(mel)

    if "cqt" in tipos:
        yield "cqt", espectro_cqt(audio)
