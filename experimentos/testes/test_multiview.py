"""Integridade dos pares sem importar TensorFlow ou acessar o acervo."""

import unittest

from experimentos.p1_multiview_2019.dados import conferir_registros


class TesteMultiview(unittest.TestCase):
    def registro(self):
        return {"id": "PA_T_0000001", "classe": 0, "cqt": "cqt/PA_T_0000001.npz",
                "multitaper": "multitaper/PA_T_0000001.npz"}

    def test_ids_e_vistas_pareados(self):
        r = self.registro()
        conferir_registros([r])
        for chave, valor in (("cqt", "cqt/PA_T_0000002.npz"), ("classe", 2),
                              ("multitaper", "cqt/PA_T_0000001.npz"),
                              ("cqt", "/cqt/PA_T_0000001.npz"),
                              ("cqt", "cqt/../PA_T_0000001.npz")):
            with self.assertRaises(ValueError):
                conferir_registros([r | {chave: valor}])
        with self.assertRaises(ValueError):
            conferir_registros([r, r])
        with self.assertRaises(ValueError):
            conferir_registros([])

    def test_rejeita_mistura_de_particoes(self):
        r = self.registro()
        dev = {k: v.replace("PA_T_", "PA_D_") if isinstance(v, str) else v for k, v in r.items()}
        with self.assertRaisesRegex(ValueError, "misture"):
            conferir_registros([r, dev])
        ev = {k: v.replace("PA_T_", "PA_E_") if isinstance(v, str) else v for k, v in r.items()}
        with self.assertRaises(ValueError):
            conferir_registros([ev])


if __name__ == "__main__":
    unittest.main()
