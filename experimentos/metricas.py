"""Entrada compatível com comandos e imports das execuções anteriores."""

import sys
from importlib import import_module

modulo = import_module("experimentos.comum.metricas")

sys.modules[__name__] = modulo
