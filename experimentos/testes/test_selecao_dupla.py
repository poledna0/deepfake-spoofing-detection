"""Garante que EER e min t-DCF preservam checkpoints de épocas distintas."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from experimentos.p1_treino_2019.treinar import criar_selecao


class Callback:
    pass


class Modelo:
    stop_training = False
    epoca = 1

    def predict(self, *args, **kwargs):
        return np.array([-2., -1., 1., 2.])

    def save(self, caminho):
        caminho.write_text(str(self.epoca))


class TesteSelecaoDupla(unittest.TestCase):
    def test_checkpoint_e_parada_seguem_min_tdcf(self):
        metricas = [
            {"eer": 0.1, "min_tdcf": 0.3, "auc": 0.9},
            {"eer": 0.2, "min_tdcf": 0.2, "auc": 0.8},
            {"eer": 0.3, "min_tdcf": 0.4, "auc": 0.7},
        ]
        registros = [{"classe": int(i > 1), "id": str(i), "locutor": "p", "rotulo": "r",
                      "condicao_acustica": "aaa", "ataque": "-"} for i in range(4)]
        with TemporaryDirectory() as temp:
            pasta = Path(temp)
            keras = SimpleNamespace(callbacks=SimpleNamespace(Callback=Callback))
            c = criar_selecao(keras, None, registros, pasta, 1, True, 0, 100, (0.1, 0.1, 0.1), "min_tdcf")
            c.model = Modelo()
            c.fase = "ajuste"
            c.on_train_begin()
            with patch("experimentos.p1_treino_2019.treinar.medir", side_effect=metricas):
                for i in range(3):
                    c.model.epoca = i + 1
                    c.on_epoch_begin(i)
                    logs = {"loss": 0.2}
                    c.on_epoch_end(i, logs)
                    self.assertEqual(logs["val_min_tdcf"], metricas[i]["min_tdcf"])
            self.assertEqual((pasta / "criterios/eer/melhor.keras").read_text(), "1")
            self.assertEqual((pasta / "criterios/min_tdcf/melhor.keras").read_text(), "2")
            self.assertEqual((pasta / "melhor.keras").read_text(), "2")
            self.assertEqual(json.loads((pasta / "melhor.json").read_text())["epoca"], 2)
            self.assertTrue(c.model.stop_training)
