"""Teste CPU sintético das duas entradas, fusões, ajuste e recarregamento."""

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.comum.caminhos import SAIDA
from experimentos.comum.recursos import versao_codigo
from experimentos.p1_multiview_2019.dados import dataset_pareado
from experimentos.p1_multiview_2019.modelos import VISTAS, criar_modelo, liberar_ajuste


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extrator", choices=("mini_teste", "resnet50"), default="mini_teste")
    parser.add_argument("--saida", type=Path)
    args = parser.parse_args()
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    keras = tf.keras
    destino = args.saida or SAIDA / "p1_multiview_2019" / datetime.now().strftime("teste_cpu_%Y%m%d_%H%M%S")
    destino = destino.expanduser().resolve()
    destino.mkdir(parents=True, exist_ok=False)

    def mini(**kwargs):
        entrada = keras.Input(kwargs["input_shape"])
        x = keras.layers.Conv2D(8, 3, strides=16, padding="same")(entrada)
        x = keras.layers.BatchNormalization()(x)
        return keras.Model(entrada, x, name=kwargs["name"])

    resultados = []
    with TemporaryDirectory() as temp:
        raiz, registros = Path(temp), []
        for i in range(4):
            id_ = f"PA_T_{i:07}"
            registro = {"id": id_, "classe": i % 2}
            for n, vista in enumerate(VISTAS):
                p = raiz / vista / f"{id_}.npz"
                p.parent.mkdir(exist_ok=True)
                np.savez_compressed(p, **{vista: np.full((224, 224), i * 30 + n * 5, dtype=np.uint8)})
                registro[vista] = p.relative_to(raiz).as_posix()
            registros.append(registro)
        dataset = dataset_pareado(registros, raiz, lote=2)
        # Conferir os valores do mesmo ID nos dois ramos, além do formato.
        for i, (x, y) in enumerate(dataset.unbatch()):
            assert int(y) == i % 2
            for n, vista in enumerate(VISTAS):
                np.testing.assert_array_equal(x[vista].numpy(), np.full((224, 224, 3), i * 30 + n * 5))
        entradas, classes = next(iter(dataset))
        for fusao in ("concatenacao", "atencao"):
            keras.backend.clear_session()
            keras.utils.set_random_seed(42)
            modelo = criar_modelo(keras, fusao, pesos=None, construtor=mini if args.extrator == "mini_teste" else None)
            assert set(modelo.input) == set(VISTAS)
            for fase in ("cabeca", "ajuste"):
                if fase == "ajuste":
                    liberar_ajuste(modelo, keras)
                modelo.compile(optimizer=keras.optimizers.Adam(1e-4),
                               loss=keras.losses.BinaryCrossentropy(from_logits=True), jit_compile=False)
                pesos_antes = {v: modelo.get_layer(f"extrator_{v}").weights[0].numpy().copy() for v in VISTAS}
                perda = float(modelo.train_on_batch(entradas, classes))
                assert np.isfinite(perda)
                for vista in VISTAS:
                    pesos_depois = modelo.get_layer(f"extrator_{vista}").weights[0].numpy()
                    if fase == "cabeca":
                        np.testing.assert_array_equal(pesos_antes[vista], pesos_depois)
                    else:
                        assert np.any(pesos_antes[vista] != pesos_depois), "Extrator não foi ajustado"
                resultados.append({"fusao": fusao, "fase": fase, "perda_sintetica": perda})
            for vista in VISTAS:
                base = modelo.get_layer(f"extrator_{vista}")
                assert base.trainable_weights
                assert all(not c.trainable for c in base.layers if isinstance(c, keras.layers.BatchNormalization))
            antes = modelo(entradas, training=False).numpy()
            variaveis = {v: tf.Variable(entradas[v]) for v in VISTAS}
            with tf.GradientTape() as tape:
                objetivo = tf.reduce_sum(modelo(variaveis, training=False))
            gradientes = tape.gradient(objetivo, list(variaveis.values()))
            for gradiente in gradientes:
                assert gradiente is not None and np.isfinite(gradiente.numpy()).all()
                assert np.any(gradiente.numpy() != 0), "Uma das vistas não influencia a saída"
            caminho = destino / f"{fusao}.keras"
            modelo.save(caminho)
            restaurado = keras.models.load_model(caminho, compile=False)
            np.testing.assert_allclose(antes, restaurado(entradas, training=False).numpy(), rtol=1e-5, atol=1e-5)
            assert antes.shape == (2, 1)
            resultados.append({"fusao": fusao, "parametros": modelo.count_params()})
            del restaurado, modelo
    (destino / "concluido.json").write_text(json.dumps({"teste_sintetico": True, "extrator": args.extrator,
        "pesos": None, "gpu": False, "semente": 42, "tensorflow": tf.__version__,
        "keras": keras.__version__, "numpy": np.__version__, "commit": versao_codigo(),
        "fontes_sha256": {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                          for n in ("modelos.py", "dados.py", "verificar.py")},
        "resultados": resultados}, indent=2), encoding="utf-8")
    print(f"Duas fusões verificadas em CPU. Extrator: {args.extrator}. Não mede desempenho de detecção. Saída: {destino}")


if __name__ == "__main__":
    main()
