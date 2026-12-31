"""Regressões de integridade e métricas do experimento de generalização."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from espectrogramas.representacoes import TIPOS
from experimentos.p1_generalizacao_2019.avaliar import (
    PARTES, conferir_congelados, consolidar, digest, executar, json_seguro, relatorio,
)


class TesteAvaliacao(unittest.TestCase):
    def test_escore_igual_ao_limiar_e_rejeitado(self):
        registros = [{"classe": c} for c in (0, 0, 1, 1)]
        r = relatorio(registros, np.array([-2., -3., -2., 1.]), (0.05, 0.05, 0.1), 2.)
        self.assertEqual(r["rejeicao_genuinos_limiar_dev"], 0.5)
        self.assertEqual(r["aceitacao_replay_limiar_dev"], 0)

    def test_limiar_dev_permanece_fixo(self):
        registros = [{"classe": c} for c in (0, 0, 1, 1)]
        r = relatorio(registros, np.array([-3., -1., 1., 3.]), (0.05, 0.05, 0.1), 2.)
        self.assertEqual(r["eer"], 0)
        self.assertEqual(r["rejeicao_genuinos_limiar_dev"], 0.5)
        self.assertEqual(r["aceitacao_replay_limiar_dev"], 0)

    def test_alteracao_checkpoint_detectada(self):
        with TemporaryDirectory() as temp:
            pasta = Path(temp)
            arquivos = {"melhor.keras": "modelo_sha256", "escores_dev.csv": "escores_dev_sha256",
                        "config.json": "config_sha256"}
            m = {"modelos": {"cqt": {"pasta": str(pasta)}}, "catalogos": {}, "catalogos_sha256": {}}
            for nome, chave in arquivos.items():
                (pasta / nome).write_text("original")
                m["modelos"]["cqt"][chave] = digest(pasta / nome)
            for parte in PARTES:
                p = pasta / f"{parte}.csv"
                p.write_text("id,classe")
                m["catalogos"][parte] = str(p)
                m["catalogos_sha256"][parte] = digest(p)
            conferir_congelados(m, "cqt")
            (pasta / "melhor.keras").write_text("alterado")
            with self.assertRaisesRegex(ValueError, "mudou"):
                conferir_congelados(m, "cqt")

    def test_fluxo_inferencia_e_consolidacao_cpu(self):
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            modelos = raiz / "modelo"
            modelos.mkdir()
            entrada = tf.keras.Input((224, 224, 3))
            x = tf.keras.layers.GlobalAveragePooling2D()(entrada)
            saida = tf.keras.layers.Dense(1, kernel_initializer="ones", bias_initializer="zeros")(x)
            tf.keras.Model(entrada, saida).save(modelos / "melhor.keras")
            (modelos / "config.json").write_text("{}")
            (modelos / "escores_dev.csv").write_text("id,escore\n")
            item = {"pasta": str(modelos), "modelo_sha256": digest(modelos / "melhor.keras"),
                    "config_sha256": digest(modelos / "config.json"),
                    "escores_dev_sha256": digest(modelos / "escores_dev.csv"),
                    "limiar_cm_dev": -100., "dev_eer": 0.1, "dev_min_tdcf": 0.2}
            m = {"modelos": {t: item for t in TIPOS}, "npz": str(raiz), "catalogos": {},
                 "catalogos_sha256": {}, "gpu": {}, "lote": 3, "asv": {"taxas": [0.05, 0.05, 0.1]}}
            for parte in PARTES:
                catalogo = raiz / f"{parte}.csv"
                with catalogo.open("w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=["id", "classe", "rotulo", "condicao_acustica", "ataque", *TIPOS])
                    w.writeheader()
                    for i, valor in enumerate((10, 20, 200, 220)):
                        linha = {"id": f"{parte}_{i}", "classe": int(i > 1),
                                 "rotulo": "spoof" if i > 1 else "bonafide", "condicao_acustica": "aaa", "ataque": "AA"}
                        for tipo in TIPOS:
                            p = raiz / f"{tipo}_{parte}_{i}.npz"
                            np.savez_compressed(p, **{tipo: np.full((224, 224), valor, dtype=np.uint8)})
                            linha[tipo] = p.name
                        w.writerow(linha)
                m["catalogos"][parte] = str(catalogo)
                m["catalogos_sha256"][parte] = digest(catalogo)
            json_seguro(raiz / "manifesto.json", m)
            for tipo in TIPOS:
                executar(raiz, tipo)
                with (raiz / tipo / "escores_vistas.csv").open() as f:
                    linhas = list(csv.DictReader(f))
                self.assertEqual([r["id"] for r in linhas], [f"vistas_{i}" for i in range(4)])
            consolidar(raiz)
            with (raiz / "comparacao.csv").open() as f:
                linhas = list(csv.DictReader(f))
            self.assertEqual(len(linhas), 7)
            self.assertTrue(all(float(r["eer_vistas"]) == 0 for r in linhas))
            self.assertTrue(all(float(r["degradacao_eer_pp"]) == 0 for r in linhas))


if __name__ == "__main__":
    unittest.main()
