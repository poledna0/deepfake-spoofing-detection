"""Carregamento de um tipo de NPZ para futuros modelos de imagem no TensorFlow."""

import argparse
import csv
from pathlib import Path

import numpy as np

from espectrogramas.representacoes import TIPOS
from preparacao_dados.gerar_catalogos import ler_configuracao, resolver, PARTICOES


def ler_matriz(caminho, tipo, tamanho=(224, 224)):
    with np.load(caminho, allow_pickle=False) as arquivo:
        matriz = arquivo[tipo]
    if matriz.dtype != np.uint8 or matriz.shape != tamanho[::-1]:
        raise ValueError(f"NPZ incompatível: {caminho}")
    # Frequências altas no topo, três canais para as redes de imagem pré-treinadas.
    return np.repeat(matriz[::-1, :, None], 3, axis=2).astype(np.float32)


def criar_dataset(catalogo, raiz, tipo, tamanho=(224, 224), lote=32, treino=False, semente=42):
    import tensorflow as tf

    def registros():
        with Path(catalogo).open(encoding="utf-8", newline="") as arquivo:
            for linha in csv.DictReader(arquivo):
                yield str(Path(raiz) / linha[tipo]), int(linha["classe"])

    def carregar(caminho, classe):
        imagem = tf.numpy_function(lambda p: ler_matriz(np.asarray(p).item().decode("utf-8"), tipo, tamanho),
                                  [caminho], tf.float32)
        imagem.set_shape((tamanho[1], tamanho[0], 3))
        return imagem, classe

    dataset = tf.data.Dataset.from_generator(registros, output_signature=(
        tf.TensorSpec((), tf.string), tf.TensorSpec((), tf.int32)))
    if treino:
        dataset = dataset.shuffle(4096, seed=semente, reshuffle_each_iteration=True)
    return dataset.map(carregar, num_parallel_calls=tf.data.AUTOTUNE).batch(lote).prefetch(tf.data.AUTOTUNE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.txt"))
    parser.add_argument("--particao", choices=PARTICOES, default="train_2019")
    parser.add_argument("--tipo", choices=TIPOS, default="stft")
    parser.add_argument("--lote", type=int, default=8)
    args = parser.parse_args()
    caminho = args.config.resolve()
    geral = ler_configuracao(caminho)["geral"]
    if geral.get("formato", "npz") != "npz" or args.lote < 1:
        parser.error("O carregador usa NPZ e tamanho de lote positivo")
    catalogo = resolver(geral["saida"], caminho) / f"{args.particao}.csv"
    raiz = resolver(geral["espectrogramas"], caminho)
    tamanho = tuple(map(int, geral.get("tamanho", "224 224").split()))
    dataset = criar_dataset(catalogo, raiz, args.tipo, tamanho, args.lote, args.particao == "train_2019")
    for imagens, classes in dataset.take(1):
        print(f"Imagens: {imagens.shape} | Classes: {classes.numpy().tolist()} | Tipo: {imagens.dtype}")
        break


if __name__ == "__main__":
    main()
