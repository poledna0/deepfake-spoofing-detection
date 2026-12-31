"""Duas ResNet50 independentes com concatenação ou cross-attention bidirecional."""

VISTAS = ("cqt", "multitaper")


def criar_modelo(keras, fusao="concatenacao", pesos="imagenet", dimensao=64, cabecas=4, construtor=None):
    if fusao not in ("concatenacao", "atencao"):
        raise ValueError("Fusão precisa ser concatenacao ou atencao")
    if dimensao < 1 or cabecas < 1 or dimensao % cabecas:
        raise ValueError("Dimensão positiva precisa ser divisível pelo número de cabeças")
    construtor = construtor or keras.applications.ResNet50
    entradas, tokens = {}, {}
    for vista in VISTAS:
        entrada = keras.Input((224, 224, 3), name=vista)
        entradas[vista] = entrada
        base = construtor(include_top=False, weights=pesos, pooling=None,
                          input_shape=(224, 224, 3), name=f"extrator_{vista}")
        base.trainable = False
        x = base(keras.applications.resnet.preprocess_input(entrada), training=False)
        x = keras.layers.Reshape((-1, int(x.shape[-1])), name=f"tokens_{vista}")(x)
        x = keras.layers.Dense(dimensao, name=f"projecao_{vista}")(x)
        tokens[vista] = keras.layers.LayerNormalization(name=f"norm_{vista}")(x)
    caracteristicas = []
    for vista, outra in (("cqt", "multitaper"), ("multitaper", "cqt")):
        x = tokens[vista]
        if fusao == "atencao":
            consulta = keras.layers.MultiHeadAttention(num_heads=cabecas, key_dim=dimensao // cabecas,
                         dropout=0.1, name=f"atencao_{vista}")(query=x, value=tokens[outra], key=tokens[outra])
            x = keras.layers.Add(name=f"residual_{vista}")([x, consulta])
            x = keras.layers.LayerNormalization(name=f"norm_fusao_{vista}")(x)
        caracteristicas.append(keras.layers.GlobalAveragePooling1D(name=f"media_{vista}")(x))
    x = keras.layers.Concatenate(name="fusao")(caracteristicas)
    x = keras.layers.Dense(128, activation="relu", name="cabeca")(x)
    x = keras.layers.Dropout(0.3)(x)
    saida = keras.layers.Dense(1, dtype="float32", name="logit_spoof")(x)
    return keras.Model(entradas, saida, name=f"multiview_{fusao}")


def liberar_ajuste(modelo, keras):
    for vista in VISTAS:
        base = modelo.get_layer(f"extrator_{vista}")
        base.trainable = True
        for camada in base.layers:
            camada.trainable = not isinstance(camada, keras.layers.BatchNormalization)
        if not base.trainable_weights:
            raise RuntimeError(f"Nenhum peso liberado no ramo {vista}")
