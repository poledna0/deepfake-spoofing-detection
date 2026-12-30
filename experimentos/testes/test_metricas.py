"""Casos de referência para o critério de escolha da P1."""

import unittest
from zipfile import ZipFile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.comum.avaliador_2019 import PACOTE, oficial, taxas_asv
from experimentos.comum.metricas import medir
from experimentos.p1_treino_2019.treinar import resumir_condicoes


class TesteMetricas(unittest.TestCase):
    def test_referencia_publicada_com_pacote_2019(self):
        oficial()
        with ZipFile(PACOTE) as pacote:
            with pacote.open("tDCF_python_v1/scores/asv_dev.txt") as entrada:
                asv = np.genfromtxt(entrada, dtype=str)
            with pacote.open("tDCF_python_v1/scores/cm_dev.txt") as entrada:
                cm = np.genfromtxt(entrada, dtype=str)
        taxas = taxas_asv(*(asv[asv[:, 1] == c, 2].astype(float) for c in ("target", "nontarget", "spoof")))
        resultado = medir((cm[:, 2] == "spoof").astype(int), -cm[:, 3].astype(float), taxas)
        self.assertAlmostEqual(resultado["eer"], 0.046701084744563005)
        self.assertAlmostEqual(resultado["min_tdcf"], 0.1104983661284351)

    def test_sentido_dos_escores(self):
        self.assertEqual(medir([0, 1], [-1, 1]), {"eer": 0, "auc": 1})
        self.assertEqual(medir([0, 1], [1, -1]), {"eer": 1, "auc": 0})

    def test_empate_com_classes_desbalanceadas(self):
        self.assertEqual(medir([0, 1, 1], [2, 2, 2]), {"eer": 1.0, "auc": 0.5})

    def test_ponto_oficial(self):
        self.assertAlmostEqual(medir([1, 0, 0, 1, 0], [5, 4, 3, 2, 1])["eer"], 7 / 12)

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
