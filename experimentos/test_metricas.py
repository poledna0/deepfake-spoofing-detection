"""Casos de referência para o critério de escolha da P1."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.metricas import medir
from experimentos.treinar_p1 import resumir_condicoes


class TesteMetricas(unittest.TestCase):
    def test_sentido_dos_escores(self):
        self.assertEqual(medir([0, 1], [-1, 1]), {"eer": 0, "auc": 1})
        self.assertEqual(medir([0, 1], [1, -1]), {"eer": 1, "auc": 0})

    def test_empate_com_classes_desbalanceadas(self):
        self.assertEqual(medir([0, 1, 1], [2, 2, 2]), {"eer": 0.5, "auc": 0.5})

    def test_interpolacao(self):
        self.assertAlmostEqual(medir([1, 0, 0, 1, 0], [5, 4, 3, 2, 1])["eer"], 0.5)

    def test_dados_incompletos(self):
        for classes, escores in (([0], [1]), ([0, 1], [1]), ([0, 1], [0, np.nan])):
            with self.assertRaises(ValueError):
                medir(classes, escores)

    def test_media_e_dispersao_por_condicao(self):
        registros = [{"condicao_acustica": c, "classe": i} for c in ("aab", "aac") for i in (0, 1)]
        with TemporaryDirectory() as temp:
            resumo = resumir_condicoes(Path(temp), registros, np.array([-1, 1, 1, -1]))
        self.assertEqual(resumo, {"eer_medio_condicoes": 0.5, "desvio_eer_condicoes": 0.5})


if __name__ == "__main__":
    unittest.main()
