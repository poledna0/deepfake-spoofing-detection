"""Regras que evitam misturar protocolos, saídas e caminhos de configuração."""

import csv
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from experimentos.comum.caminhos import RAIZ_PROJETO
from experimentos.p1_arquiteturas_2019.executar import comando, main
from experimentos.p1_treino_2019.treinar import argumentos
from preparacao_dados.gerar_catalogos import ler_configuracao


class TesteProtocolos(unittest.TestCase):
    def test_comparacao_canais_muda_so_entrada(self):
        raiz = RAIZ_PROJETO / "experimentos/p1_canais_2019/protocolos"
        a, b = [dict(ler_configuracao(raiz / f"resnet50_cinza{n}_grupo0_semente42/treino.txt")["treino"])
                for n in (1, 3)]
        self.assertEqual([c for c in a if a[c] != b[c]], ["entrada"])

    def test_diferenca_controlada_entre_arquiteturas(self):
        raiz = RAIZ_PROJETO / "experimentos/p1_arquiteturas_2019/protocolos"
        a = dict(ler_configuracao(raiz / "efficientnetb0_grupo0_semente42/treino.txt")["treino"])
        b = dict(ler_configuracao(raiz / "resnet50_grupo0_semente42/treino.txt")["treino"])
        self.assertEqual([chave for chave in a if a[chave] != b[chave]], ["arquitetura"])
        c = dict(ler_configuracao(raiz / "resnet50_grupo0_semente43/treino.txt")["treino"])
        self.assertEqual([chave for chave in b if b[chave] != c[chave]], ["semente"])

    def test_snapshot_resolve_txt_e_separa_os_sete_modelos(self):
        with TemporaryDirectory() as temp:
            raiz = Path(temp)
            config = raiz / "maquina.txt"
            config.write_text("[geral]\nsaida = csv\nespectrogramas = mapas\nasv_dev = asv\n")
            protocolo = RAIZ_PROJETO / "experimentos/p1_arquiteturas_2019/protocolos/resnet50_grupo0_semente42/treino.txt"
            destino = raiz / "execucao"
            argv = ["executar", "--config", str(config), "--protocolo", str(protocolo), "--saida", str(destino)]

            def executar(cli, **kwargs):
                args = argumentos(cli[3:])
                pasta = args.saida
                pasta.mkdir()
                c = {"criterio": args.criterio, "arquitetura": args.arquitetura, "semente": args.semente}
                (pasta / "config.json").write_text(json.dumps(c))
                (pasta / "melhor.json").write_text(json.dumps({"min_tdcf": 0.1, "eer": 0.2, "epoca": 1}))
                (pasta / "melhor.keras").write_bytes(b"modelo")
                (pasta / "historico.csv").write_text("min_tdcf,eer\n0.1,0.2\n")

            with patch.object(sys, "argv", argv), patch(
                    "experimentos.p1_arquiteturas_2019.executar.versao_codigo", return_value="teste"), patch(
                    "experimentos.p1_arquiteturas_2019.executar.subprocess.run", side_effect=executar) as run:
                main()
            self.assertEqual(run.call_count, 8)
            snapshot = ler_configuracao(destino / "maquina.txt")["geral"]
            self.assertEqual(Path(snapshot["saida"]), raiz / "csv")
            self.assertEqual(Path(snapshot["asv_dev"]), raiz / "asv")
            with (destino / "resumo_dev.csv").open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertEqual(len(set(r["tipo"] for r in rows)), 7)
            with self.assertRaises(FileExistsError):
                with patch.object(sys, "argv", argv):
                    main()


if __name__ == "__main__":
    unittest.main()
