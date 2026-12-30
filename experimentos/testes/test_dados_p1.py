"""Testes com arquivos locais pequenos, sem os pacotes da base."""

import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from espectrogramas.representacoes import TIPOS
from experimentos.comum.dados_p1 import conferir_npz, registros_acervo
from preparacao_dados.carregamento import ler_matriz


class TesteDadosP1(unittest.TestCase):
    def test_sete_mapas_e_extra_fora_do_csv(self):
        with TemporaryDirectory() as pasta:
            raiz = Path(pasta)
            resumo = {"base": "2019-pa", "particao": "dev", "linhas_protocolo": 1,
                      "flacs_sem_protocolo": 1, "falhas": 0}
            (raiz / "dev_2019_resumo.json").write_text(json.dumps(resumo), encoding="utf-8")
            matriz = np.eye(224, dtype=np.uint8)
            linha = {"id": "PA_D_0000001"}
            for tipo in TIPOS:
                diretorio = raiz / tipo / "2019-pa/ASVspoof2019_PA_dev/flac"
                diretorio.mkdir(parents=True)
                for i in (1, 2):
                    caminho = diretorio / f"PA_D_{i:07}.npz"
                    np.savez_compressed(caminho, **{tipo: matriz})
                    if i == 1:
                        linha[tipo] = caminho.relative_to(raiz).as_posix()
            with (raiz / "dev_2019.csv").open("w", encoding="utf-8", newline="") as arquivo:
                escritor = csv.DictWriter(arquivo, fieldnames=linha.keys())
                escritor.writeheader()
                escritor.writerow(linha)
            dados = list(registros_acervo(raiz, raiz, "dev_2019", TIPOS))
            self.assertEqual([r["id"] for r in dados], ["PA_D_0000001", "PA_D_0000002"])
            conferir_npz(raiz, {"dev": dados}, raiz / "ok.csv", TIPOS)
            (raiz / dados[1]["stft"]).unlink()
            (raiz / dados[0]["logmel"]).write_bytes(b"truncado")
            registros = registros_acervo(raiz, raiz, "dev_2019", TIPOS)
            with self.assertRaisesRegex(ValueError, "relatório"):
                conferir_npz(raiz, {"dev": registros}, raiz / "erros.csv", TIPOS)
            with (raiz / "erros.csv").open(encoding="utf-8") as arquivo:
                erros = list(csv.DictReader(arquivo))
            self.assertEqual([(r["tipo"], r["id"]) for r in erros],
                             [("logmel", "PA_D_0000001"), ("stft", "PA_D_0000002")])

    def test_orientacao_e_escala(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "mapa.npz"
            matriz = np.array([[0, 128, 255], [3, 2, 1]], dtype=np.uint8)
            np.savez_compressed(caminho, stft=matriz)
            imagem = ler_matriz(caminho, "stft", (3, 2))
            self.assertEqual(imagem.dtype, np.float32)
            np.testing.assert_array_equal(imagem, np.repeat(matriz[::-1, :, None], 3, axis=2))
            cinza = ler_matriz(caminho, "stft", (3, 2), canais=1)
            np.testing.assert_array_equal(cinza, imagem[:, :, :1])
            with self.assertRaises(ValueError):
                ler_matriz(caminho, "stft", (3, 2), canais=2)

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
