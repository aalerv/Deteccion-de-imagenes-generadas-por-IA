"""Metricas por generador: exactitud, F1 y AUC frente a reales de prueba 1:1."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from .datos import REAL


def por_generador(prueba: pd.DataFrame, prob: np.ndarray, vistos: list[str],
                  umbral: float = 0.5, semilla: int = 0) -> pd.DataFrame:
    """Una fila por generador: sus n falsas frente a n reales de prueba.

    Las reales se eligen con una unica permutacion fija y se toman las n
    primeras, de modo que todos los generadores usan el mismo subconjunto de
    reales y la proporcion es siempre 1:1. La clase positiva es la falsa.
    """
    prob = np.asarray(prob)
    p_reales = prob[(prueba.generador == REAL).to_numpy()]
    p_reales = p_reales[np.random.default_rng(semilla).permutation(len(p_reales))]
    filas = []
    for gen in sorted(prueba.generador.unique()):
        if gen == REAL:
            continue
        p_fake = prob[(prueba.generador == gen).to_numpy()]
        p_real = p_reales[:len(p_fake)]
        y = np.r_[np.zeros(len(p_real)), np.ones(len(p_fake))]
        p = np.r_[p_real, p_fake]
        pred = (p >= umbral).astype(int)
        filas.append({
            "generador_prueba": gen,
            "visto": gen in vistos,
            "acc": float(np.mean(pred == y)),
            "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p),
            "acc_real": float(np.mean(p_real < umbral)),
            "acc_falsa": float(np.mean(p_fake >= umbral)),
            "n_real": len(p_real),
            "n_falsa": len(p_fake),
        })
    return pd.DataFrame(filas)
