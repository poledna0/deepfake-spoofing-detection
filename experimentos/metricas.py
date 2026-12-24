"""Métricas de desenvolvimento. Classe positiva = replay, escore maior = mais suspeito."""

import numpy as np
from sklearn.metrics import auc, roc_curve


def medir(classes, escores):
    classes = np.asarray(classes)
    escores = np.asarray(escores, dtype=np.float64)
    if classes.ndim != 1 or classes.shape != escores.shape or set(classes) != {0, 1}:
        raise ValueError("Informe um escore por áudio e as duas classes 0 e 1")
    if not np.isfinite(escores).all():
        raise ValueError("Escore inválido na validação")

    fpr, tpr, _ = roc_curve(classes, escores, drop_intermediate=False)
    # Interpolar entre os pontos que cercam o cruzamento de FPR e FNR.
    diferenca = fpr - (1 - tpr)
    i = np.searchsorted(diferenca, 0)
    fracao = -diferenca[i - 1] / (diferenca[i] - diferenca[i - 1])
    eer = fpr[i - 1] + fracao * (fpr[i] - fpr[i - 1])
    return {"eer": float(eer), "auc": float(auc(fpr, tpr))}
