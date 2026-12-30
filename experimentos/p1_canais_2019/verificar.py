"""Confere em CPU a equivalência inicial e a serialização dos dois braços."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf

from experimentos.p1_treino_2019.treinar import criar_modelo


def main():
    keras = tf.keras
    x = np.random.default_rng(42).uniform(0, 255, (2, 224, 224, 1)).astype("float32")
    saidas = []
    parametros = []
    with TemporaryDirectory() as temp:
        for modo in ("cinza1", "cinza3"):
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            modelo = criar_modelo(keras, "stft", "resnet50", modo, 42)
            canais = 1 if modo == "cinza1" else 3
            entrada = np.repeat(x, canais, axis=-1)
            assert modelo.input_shape == (None, 224, 224, canais)
            antes = modelo(entrada, training=False).numpy()
            destino = Path(temp) / f"{modo}.keras"
            modelo.save(destino)
            restaurado = keras.models.load_model(destino, compile=False)
            np.testing.assert_allclose(antes, restaurado(entrada, training=False).numpy(), rtol=1e-5, atol=1e-5)
            saidas.append(antes)
            parametros.append(modelo.count_params())
            del modelo, restaurado
        np.testing.assert_allclose(saidas[0], saidas[1], rtol=1e-3, atol=1e-3)
    print(f"Equivalência e recarregamento OK. Diferença máxima {np.max(np.abs(saidas[0]-saidas[1]))}")
    print(f"Parâmetros cinza1/cinza3 {parametros}")


if __name__ == "__main__":
    main()
