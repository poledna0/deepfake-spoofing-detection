"""Métricas de desenvolvimento. Classe positiva = replay, escore maior = mais suspeito."""

import numpy as np
from sklearn.metrics import roc_auc_score

from experimentos.comum.avaliador_2019 import CUSTOS, oficial


def medir(classes, escores, taxas=None):
    classes = np.asarray(classes)
    escores = np.asarray(escores, dtype=np.float64)
    if classes.ndim != 1 or classes.shape != escores.shape or set(classes) != {0, 1}:
        raise ValueError("Informe um escore por áudio e as duas classes 0 e 1")
    if not np.isfinite(escores).all():
        raise ValueError("Escore inválido na validação")

    # O protocolo CM exige valores maiores para genuínos. Preservar a ordem nos empates.
    genuinos = -escores[classes == 0]
    ataques = -escores[classes == 1]
    em = oficial()
    eer, _ = em.compute_eer(genuinos, ataques)
    resultado = {"eer": float(eer), "auc": float(roc_auc_score(classes, escores))}
    if taxas is not None:
        if np.unique(escores).size < 3:
            raise ValueError("O min t-DCF oficial exige pelo menos três valores de escore distintos")
        curva, _ = em.compute_tDCF(genuinos, ataques, *taxas, CUSTOS, False)
        resultado["min_tdcf"] = float(np.min(curva))
    return resultado
