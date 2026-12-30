"""Raízes estáveis, independentes do diretório de execução."""

from pathlib import Path

RAIZ_PROJETO = Path(__file__).resolve().parents[2]
SAIDA = RAIZ_PROJETO / "experimentos" / "saida"
