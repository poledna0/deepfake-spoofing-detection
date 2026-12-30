"""Confere as restrições do servidor sem alocar GPU."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from espectrogramas.representacoes import TIPOS
from experimentos.p1_treino_2019.treinar import argumentos, configurar_gpu, pausa_lote, treinar_sequencia


class TesteExecucao(unittest.TestCase):
    def test_pausa_proporcional_e_minimo(self):
        self.assertAlmostEqual(pausa_lote(0.070, 70, 0), 0.030)
        self.assertAlmostEqual(pausa_lote(0.070, 70, 50), 0.050)
        self.assertEqual(pausa_lote(0.070, 100, 0), 0)

    def test_cota_do_piloto(self):
        caminho = Path(__file__).resolve().parents[1] / "p1_treino_2019" / "config.exemplo.txt"
        args = argumentos(["--config", str(caminho), "--exigir-gpu", "--lote", "32"])
        self.assertEqual((args.memoria_gpu_mib, args.tempo_ativo_pct, args.lote), (10240, 70, 32))

    def test_recusa_percentual_invalido(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "gpu.txt"
            for valor in (0, 101):
                caminho.write_text(f"[gpu]\nindice = 0\nmemoria_gib = 10\ntempo_ativo_pct = {valor}\n",
                                   encoding="utf-8")
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    argumentos(["--config", str(caminho)])

    def test_cpu_por_padrao(self):
        config = Mock()
        self.assertEqual(configurar_gpu(config, None, None), [])
        config.set_visible_devices.assert_called_once_with([], "GPU")
        config.set_logical_device_configuration.assert_not_called()

    def test_limite_e_isolamento(self):
        config = Mock()
        placas = [Mock(), Mock()]
        config.list_physical_devices.return_value = placas
        self.assertEqual(configurar_gpu(config, 1, 4608), [placas[1]])
        config.set_visible_devices.assert_called_once_with([placas[1]], "GPU")
        config.LogicalDeviceConfiguration.assert_called_once_with(memory_limit=4608)
        config.set_logical_device_configuration.assert_called_once_with(
            placas[1], [config.LogicalDeviceConfiguration.return_value])
        with self.assertRaises(RuntimeError):
            configurar_gpu(config, 2, 4608)

    def test_serie_herda_limite_e_separa_saidas(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "gpu.txt"
            caminho.write_text("[gpu]\nindice = 1\nmemoria_gib = 4.5\npausa_ms = 75\n", encoding="utf-8")
            args = argumentos(["--config", str(caminho), "--tipos", "todos", "--exigir-gpu",
                               "--teste-rapido", "--saida", str(Path(pasta) / "serie")])
            with patch("experimentos.p1_treino_2019.treinar.subprocess.run") as executar:
                treinar_sequencia(args)
            self.assertEqual(executar.call_count, 7)
            for tipo, chamada in zip(TIPOS, executar.call_args_list, strict=True):
                filho = argumentos(chamada.args[0][3:])
                self.assertEqual(filho.tipos, (tipo,))
                self.assertEqual(filho.saida, args.saida / tipo)
                self.assertEqual((filho.gpu, filho.memoria_gpu_mib, filho.pausa_ms), (1, 4608, 75))
                self.assertTrue(filho.teste_rapido)
                self.assertTrue(chamada.kwargs["check"])

    def test_recusa_gpu_sem_teto(self):
        with TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "gpu.txt"
            caminho.write_text("[gpu]\nindice = 0\n", encoding="utf-8")
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                argumentos(["--config", str(caminho)])


if __name__ == "__main__":
    unittest.main()
