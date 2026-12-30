"""Entrada compatível com comandos e imports das execuções anteriores."""

import sys
from importlib import import_module

modulo = import_module("experimentos.p1_treino_2019.testar_fluxo")

if __name__ == "__main__":
    modulo.main()
elif __name__.startswith("experimentos."):
    sys.modules[__name__] = modulo
