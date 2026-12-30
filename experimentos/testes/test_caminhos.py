"""Regressões de caminhos após separar módulos comuns e etapas."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from experimentos.comum.avaliador_2019 import PACOTE
from experimentos.comum.caminhos import RAIZ_PROJETO, SAIDA
from experimentos.comum.recursos import ler_gpu
from experimentos.p1_treino_2019.treinar import argumentos
from preparacao_dados.gerar_catalogos import resolver


class TesteCaminhos(unittest.TestCase):
    def test_config_padrao_e_cache_independem_da_pasta_atual(self):
        anterior = Path.cwd()
        with TemporaryDirectory() as pasta:
            try:
                os.chdir(pasta)
                args = argumentos(["--cpu", "--conferir"])
                self.assertEqual(args.config, RAIZ_PROJETO / "preparacao_dados/config.txt")
                self.assertEqual(PACOTE, SAIDA / "tdcf2019.zip")
                self.assertTrue(args.config.is_file())
            finally:
                os.chdir(anterior)

    def test_caminhos_relativos_partem_do_txt(self):
        with TemporaryDirectory() as pasta:
            config = Path(pasta) / "config" / "gpu.txt"
            self.assertEqual(resolver("../dados", config), Path(pasta) / "dados")
            self.assertEqual(resolver("~/dados", config), Path.home() / "dados")

    def test_imports_anteriores_usam_os_mesmos_objetos(self):
        from experimentos.avaliador_2019 import PACOTE as anterior
        from experimentos.treinar_p1 import argumentos as entrada_antiga
        from experimentos.metricas import medir as metrica_antiga
        from experimentos.comum.metricas import medir

        self.assertEqual(anterior, PACOTE)
        self.assertIs(entrada_antiga, argumentos)
        self.assertIs(metrica_antiga, medir)

    def test_opcoes_gpu_compartilhadas(self):
        self.assertEqual(ler_gpu({"indice": "1", "memoria_gib": "4.5", "tempo_ativo_pct": "70"}),
                         {"gpu": 1, "memoria_gpu_mib": 4608, "tempo_ativo_pct": 70, "pausa_ms": 0})
        for valor in ("nan", "inf", "-1"):
            with self.assertRaises(ValueError):
                ler_gpu({"indice": "0", "memoria_gib": valor})


if __name__ == "__main__":
    unittest.main()
