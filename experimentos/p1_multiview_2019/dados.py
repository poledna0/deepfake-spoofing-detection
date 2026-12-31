"""Carrega as duas vistas do mesmo ID com uma única classe e um único embaralhamento."""

import re
from pathlib import Path, PurePosixPath

import numpy as np

from preparacao_dados.carregamento import ler_matriz
from experimentos.p1_multiview_2019.modelos import VISTAS


def conferir_registros(registros):
    ids = set()
    particoes = set()
    if not registros:
        raise ValueError("Informe gravações pareadas")
    for r in registros:
        id_ = r["id"]
        if id_ in ids or not re.fullmatch(r"PA_[TD]_[0-9]+", id_):
            raise ValueError("ID duplicado ou fora de treino/dev 2019")
        ids.add(id_)
        particoes.add(id_.split("_")[1])
        if r["classe"] not in (0, 1):
            raise ValueError("Classe deve ser 0 ou 1")
        for vista in VISTAS:
            p = PurePosixPath(r[vista])
            if (p.is_absolute() or ".." in p.parts or "\\" in r[vista] or ":" in r[vista]
                    or not p.parts or p.parts[0] != vista or p.stem != id_ or p.suffix != ".npz"):
                raise ValueError(f"Vista {vista} não pertence ao ID {id_}")
    if len(particoes) != 1:
        raise ValueError("Não misture treino e desenvolvimento no mesmo dataset")


def dataset_pareado(registros, raiz, lote=8, treino=False, semente=42):
    conferir_registros(registros)
    if lote < 1:
        raise ValueError("Lote deve ser positivo")
    import tensorflow as tf
    caminhos = {v: [str(Path(raiz) / r[v]) for r in registros] for v in VISTAS}
    classes = [r["classe"] for r in registros]
    dataset = tf.data.Dataset.from_tensor_slices((caminhos, classes))
    if treino:
        dataset = dataset.shuffle(len(registros), seed=semente, reshuffle_each_iteration=True)

    def carregar(pastas, classe):
        def ler(a, b):
            # Leitura sequencial das vistas mantém o mesmo ID e evita parsing NPY concorrente.
            return tuple(ler_matriz(np.asarray(p).item().decode("utf-8"), v) for p, v in zip((a, b), VISTAS))
        imagens = tf.numpy_function(ler, [pastas[v] for v in VISTAS], [tf.float32, tf.float32])
        for imagem in imagens:
            imagem.set_shape((224, 224, 3))
        return dict(zip(VISTAS, imagens)), classe

    return dataset.map(carregar, num_parallel_calls=1).batch(lote).prefetch(1)
