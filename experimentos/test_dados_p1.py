"""Testes com arquivos locais pequenos, sem os pacotes da base."""

import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from experimentos.dados_p1 import conferir_npz
from preparacao_dados.carregamento import ler_matriz


class TesteDadosP1(unittest.TestCase):
    def test_orientacao_e_escala(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "mapa.npz"
            matriz = np.array([[0, 128, 255], [3, 2, 1]], dtype=np.uint8)
            np.savez_compressed(caminho, stft=matriz)
            imagem = ler_matriz(caminho, "stft", (3, 2))
            self.assertEqual(imagem.dtype, np.float32)
            np.testing.assert_array_equal(imagem, np.repeat(matriz[::-1, :, None], 3, axis=2))

    def test_varredura_continua_depois_de_erros(self):
        with TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            matriz = np.zeros((224, 224), dtype=np.uint8)
            np.savez_compressed(raiz / "constante.npz", stft=matriz)
            matriz[0, 0] = 255
            np.savez_compressed(raiz / "valido.npz", stft=matriz)
            np.savez_compressed(raiz / "chave.npz", logmel=matriz)
            np.savez_compressed(raiz / "tipo.npz", stft=matriz.astype(float))
            np.savez_compressed(raiz / "forma.npz", stft=matriz[:10])
            (raiz / "truncado.npz").write_bytes((raiz / "valido.npz").read_bytes()[:50])

            def registros(nomes):
                return [{"id": nome, "stft": nome + ".npz"} for nome in nomes]

            dados = {"train": registros(["ausente", "truncado", "chave"]),
                     "dev": registros(["tipo", "forma", "constante", "valido"])}
            relatorio = raiz / "conferencia.csv"
            with self.assertRaisesRegex(ValueError, "relatório"):
                conferir_npz(raiz, dados, relatorio)
            with relatorio.open(encoding="utf-8") as arquivo:
                linhas = list(csv.DictReader(arquivo))
            self.assertEqual([r["situacao"] for r in linhas], ["falha"] * 5 + ["aviso"])
            self.assertEqual(linhas[-1]["id"], "constante")
            self.assertEqual(linhas[-1]["particao"], "dev")
            conferir_npz(raiz, {"train": registros(["valido"])}, raiz / "ok.csv")


if __name__ == "__main__":
    unittest.main()
