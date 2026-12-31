"""Alinhamento por ID, limiar aplicável, integridade e limites do diagnóstico."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.comum.avaliador_2019 import oficial
from experimentos.comum.metricas import medir
from experimentos.p1_complementaridade_2019.analisar import (
    METADADOS, alinhar, comparar_erros, contagens, ler_modelo, main, ponto_operacional,
)
from experimentos.p1_complementaridade_2019.explicar_par import main as explicar_par


class TesteComplementaridade(unittest.TestCase):
    def test_reconstroi_par_invertido_e_detecta_tabela_alterada(self):
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            self.fixture(raiz, "a")
            self.fixture(raiz, "b", reverso=True)
            config = raiz / "analise.txt"
            config.write_text("[modelos]\na = a\nb = b\n")
            analise = raiz / "analise"
            main(["--config", str(config), "--saida", str(analise)])
            destino = raiz / "explicacao"
            cli = ["--analise", str(analise), "--modelo-a", "b", "--modelo-b", "a", "--saida", str(destino)]
            explicar_par(cli)
            with (destino / "casos.csv").open() as f:
                casos = list(csv.DictReader(f))
            self.assertEqual(len(casos), 6)
            self.assertEqual({r["categoria"] for r in casos}, {"ambos_acertam"})
            with self.assertRaises(FileExistsError):
                explicar_par(cli)
            with (analise / "pares.csv").open() as f:
                linhas = list(csv.DictReader(f))
            linhas[0]["erros_ambos"] = "999"
            with (analise / "pares.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=linhas[0]); w.writeheader(); w.writerows(linhas)
            cli[-1] = str(raiz / "invalida")
            with self.assertRaisesRegex(ValueError, "Contagem inconsistente"):
                explicar_par(cli)

    def fixture(self, raiz, nome, reverso=False):
        pasta = raiz / nome
        pasta.mkdir()
        config = {"grupo": 0, "teste_rapido": False, "criterio": "min_tdcf",
                  "sha256": {"train": "a" * 64, "dev": "b" * 64},
                  "asv_dev": {"taxas": [0.1, 0.1, 0.5]}, "quantidades": {"dev": 6}}
        classes = np.array([0, 0, 0, 1, 1, 1])
        escores = np.array([-3, -2, -1, 1, 2, 3], dtype=float)
        melhor = {**medir(classes, escores, config["asv_dev"]["taxas"]), "criterio_selecao": "min_tdcf"}
        (pasta / "config.json").write_text(json.dumps(config))
        (pasta / "melhor.json").write_text(json.dumps(melhor))
        linhas = [{"base": "2019-pa", "particao": "dev", "id": f"PA_D_{i:07}",
                   "locutor": f"locutor_{i}", "rotulo": "spoof" if classe else "bonafide",
                   "condicao_acustica": "aac" if i % 2 else "aab", "ataque": "AA" if classe else "-",
                   "logit_spoof": valor, "escore_cm": -valor}
                  for i, (classe, valor) in enumerate(zip(classes, escores))]
        if reverso:
            linhas.reverse()
        self.salvar(pasta, linhas)
        return pasta

    def salvar(self, pasta, linhas):
        with (pasta / "escores_dev.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=(*METADADOS, "logit_spoof", "escore_cm"))
            w.writeheader()
            w.writerows(linhas)

    def test_sobreposicao_e_oraculo(self):
        r = comparar_erros([1, 0, 0, 1], [0, 1, 0, 1])
        self.assertEqual(r["erros_ambos"], 1)
        self.assertEqual(r["erros_so_a"], 1)
        self.assertEqual(r["erros_so_b"], 1)
        self.assertEqual(r["ganho_oraculo_sobre_melhor"], 1)
        self.assertAlmostEqual(r["jaccard_erros"], 1 / 3)
        self.assertIsNone(comparar_erros([0, 0], [0, 0])["jaccard_erros"])
        self.assertIsNone(contagens(np.array([0]), np.array([1]))["taxa_aceitacao_replay"])

    def test_limiar_nao_divide_empates(self):
        classes = np.array([0, 0, 0, 1, 1, 1])
        logits = -np.array([0, 1, 2, 0, 1, 3], dtype=float)
        taxas = (0.1, 0.1, 0.5)
        limiar, custo, pred = ponto_operacional(classes, logits, taxas)
        for valor in set(logits):
            self.assertEqual(len(set(pred[logits == valor])), 1)
        frr, far, t = oficial().compute_det_curve(-logits[classes == 0], -logits[classes == 1])
        if limiar < (-logits).min():
            indice = 0
        else:
            indice = np.flatnonzero(t == limiar)[-1]
        c = contagens(classes, pred)
        self.assertAlmostEqual(c["taxa_rejeicao_genuinos"], frr[indice])
        self.assertAlmostEqual(c["taxa_aceitacao_replay"], far[indice])
        self.assertTrue(np.isfinite(custo))

    def test_fluxo_alinha_ids_e_nao_sobrescreve(self):
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            self.fixture(raiz, "a")
            self.fixture(raiz, "b", reverso=True)
            config = raiz / "analise.txt"
            config.write_text("[modelos]\na = a\nb = b\n")
            destino = raiz / "saida"
            main(["--config", str(config), "--saida", str(destino)])
            self.assertTrue((destino / "concluido.json").exists())
            with (destino / "pares.csv").open() as f:
                pares = list(csv.DictReader(f))
            self.assertEqual(len(pares), 3)
            self.assertEqual(pares[0]["erros_ambos"], "0")
            with (destino / "predicoes_dev.csv").open() as f:
                linhas = list(csv.DictReader(f))
            self.assertEqual([r["id"] for r in linhas], [f"PA_D_{i:07}" for i in range(6)])
            self.assertEqual(linhas[0]["pred_spoof_a"], linhas[0]["pred_spoof_b"])
            with self.assertRaises(FileExistsError):
                main(["--config", str(config), "--saida", str(destino)])
            c = json.loads((raiz / "a/melhor.json").read_text())
            c["eer"] = 0.3
            (raiz / "a/melhor.json").write_text(json.dumps(c))
            with self.assertRaisesRegex(ValueError, "Métricas"):
                main(["--config", str(config), "--saida", str(raiz / "invalida")])

    def test_rejeita_vazamento_duplicatas_e_metadados(self):
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            pasta = self.fixture(raiz, "a")
            outra = self.fixture(raiz, "b")
            a, b = ler_modelo("a", pasta), ler_modelo("b", outra)
            b["registros"]["PA_D_0000000"]["locutor"] = "outro"
            with self.assertRaisesRegex(ValueError, "Metadados"):
                alinhar([a, b])
            b = ler_modelo("b", outra)
            b["config"]["sha256"]["dev"] = "c" * 64
            with self.assertRaisesRegex(ValueError, "mesmo grupo"):
                alinhar([a, b])
            with (pasta / "escores_dev.csv").open() as f:
                originais = list(csv.DictReader(f))
            for campo, valor in (("particao", "eval"), ("id", "PA_E_0000000"),
                                 ("logit_spoof", "nan"), ("escore_cm", "999")):
                linhas = [dict(r) for r in originais]
                linhas[0][campo] = valor
                self.salvar(pasta, linhas)
                with self.assertRaises(ValueError):
                    ler_modelo("a", pasta)
            self.salvar(pasta, originais + [originais[0]])
            with self.assertRaisesRegex(ValueError, "duplicado"):
                ler_modelo("a", pasta)


if __name__ == "__main__":
    unittest.main()
