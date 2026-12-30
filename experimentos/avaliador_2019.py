"""Entrada compatível com comandos e imports das execuções anteriores."""

import sys
from importlib import import_module

modulo = import_module("experimentos.comum.avaliador_2019")

if __name__ == "__main__":
    modulo.main()
else:
    sys.modules[__name__] = modulo
