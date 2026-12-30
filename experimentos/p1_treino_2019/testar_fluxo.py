"""Exercita as duas fases em CPU com os CSVs locais e 32 matrizes sintéticas."""

import csv
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.comum.dados_p1 import ler_rodada
from experimentos.comum.metricas import medir
from experimentos.p1_treino_2019.treinar import argumentos, treinar
from preparacao_dados.carregamento import dataset_registros
from experimentos.comum.caminhos import RAIZ_PROJETO


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ajuste", choices=("conv5", "completo"), default="conv5")
    parser.add_argument("--arquitetura", choices=("resnet50", "efficientnetb0"), default="resnet50")
    parser.add_argument("--config", type=Path, default=RAIZ_PROJETO / "preparacao_dados/config.txt")
    modo = parser.parse_args()
    import tensorflow as tf

    args = argumentos(["--teste-rapido", "--lote", "4", "--cpu", "--tipos", "logmel",
                       "--config", str(modo.config)])
    args.pausa_ms = 1
    args.ajuste = modo.ajuste
    args.arquitetura = modo.arquitetura
    tipo, = args.tipos
    _, pasta, dados = ler_rodada(args.config.resolve(), args.grupo, args.teste_rapido, args.semente, args.tipos)
    rng = np.random.default_rng(42)
    with TemporaryDirectory() as temp:
        raiz = Path(temp)
        args.saida = raiz / "modelo"
        for linhas in dados.values():
            for linha in linhas:
                caminho = raiz / linha[tipo]
                caminho.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(caminho, **{tipo: rng.integers(256, size=(224, 224), dtype=np.uint8)})
        treinar(args, raiz, pasta, dados)
        modelo = tf.keras.models.load_model(args.saida / "melhor.keras", compile=False)
        with (args.saida / "escores_dev.csv").open(encoding="utf-8") as arquivo:
            escores = list(csv.DictReader(arquivo))
        assert [r["id"] for r in escores] == [r["id"] for r in dados["dev"]]
        assert modelo.name == f"{tipo}_{modo.arquitetura}"
        pares = [(r[tipo], r["classe"]) for r in dados["dev"]]
        dev = dataset_registros(pares, raiz, tipo, lote=args.lote)
        previstos = modelo.predict(dev, verbose=0).reshape(-1)
        np.testing.assert_allclose(previstos, [float(r["logit_spoof"]) for r in escores], atol=1e-5)
        np.testing.assert_allclose(-previstos, [float(r["escore_cm"]) for r in escores], atol=1e-5)
        melhor = json.loads((args.saida / "melhor.json").read_text(encoding="utf-8"))
        metricas = medir([alvo for _, alvo in pares], previstos)
        np.testing.assert_allclose(metricas["eer"], melhor["eer"])
        with (args.saida / "historico.csv").open(encoding="utf-8") as arquivo:
            historico = list(csv.DictReader(arquivo))
        assert [r["fase"] for r in historico] == ["cabeca", "ajuste"]
        assert melhor["eer"] == min(float(r["eer"]) for r in historico)
        print("Modelo recarregado, IDs, escores, seleção e métricas conferidos.")


if __name__ == "__main__":
    main()
