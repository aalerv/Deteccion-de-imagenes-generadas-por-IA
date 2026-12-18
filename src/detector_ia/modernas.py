"""Reales modernas (Unsplash Lite y COCO 2017) en el entrenamiento y la validacion.

Las reales de Tiny-GenImage son todas de ImageNet. Con ellas el detector llama
IA a muchas fotos actuales (fotografia de stock, moviles). Aqui se anade un
segundo conjunto de reales, repartido de forma fija por el nombre del archivo:

  - entrenamiento (70 %): sustituye una fraccion de las reales de ImageNet, de
    modo que el entrenamiento sigue 1:1;
  - validacion (15 %): mide, con el mismo esquema de 21 pares, la exactitud
    frente a los generadores no vistos usando estas reales;
  - prueba (15 %): no se usa para elegir nada; solo para la cifra final.

Las rutas van bajo una carpeta "Real" para que la recompresion previa ("fi+90")
las trate como reales.
"""
from __future__ import annotations

import hashlib
import itertools

import numpy as np
import pandas as pd

from . import busqueda as B
from .datos import RAIZ, REAL

CARPETA = RAIZ / "data" / "reales_modernas" / "Real"
FUENTES = ("unsplash", "coco")


def indice() -> pd.DataFrame:
    filas = []
    for fuente in FUENTES:
        for ruta in sorted((CARPETA / fuente).glob("*.jpg")):
            if ruta.stat().st_size < 10_000:
                continue
            h = int(hashlib.md5(ruta.name.encode()).hexdigest(), 16) % 100
            parte = "train" if h < 70 else ("val" if h < 85 else "prueba")
            filas.append({"ruta": str(ruta), "fuente": fuente, "parte": parte,
                          "generador": REAL, "etiqueta": 0})
    return pd.DataFrame(filas)


class BancoModerno:
    """Envuelve un busqueda.Banco y anade las reales modernas."""

    def __init__(self, banco: B.Banco, mod: pd.DataFrame | None = None, semilla: int = 0):
        self.b = banco
        self.mod = (mod if mod is not None else indice()).reset_index(drop=True)
        rng = np.random.default_rng(semilla)
        ent = np.flatnonzero((self.mod.parte == "train").to_numpy())
        self.mod_ent = ent[rng.permutation(len(ent))]
        self.mod_val = np.flatnonzero((self.mod.parte == "val").to_numpy())
        self.mod_prueba = np.flatnonzero((self.mod.parte == "prueba").to_numpy())

    def matriz(self, rasgo, perturbacion="original", jpeg=None):
        return self.b._matriz_df(rasgo, self.mod, perturbacion, jpeg)

    def _bloques(self, rasgo, conds):
        """Filas de cada condicion: primero el train de Tiny-GenImage y despues las modernas."""
        return np.concatenate([np.concatenate([self.b.matriz(rasgo, "train", pe, c), self.matriz(rasgo, pe, c)])
                               for pe, c in conds])

    def validar(self, miembros, jpeg=B.MEZCLA, frac: float = 0.4, jpeg_eval=None, umbral: float = 0.5,
                umbrales: list[float] | None = None):
        b = self.b
        gens = b.gens
        conds = B._condiciones(jpeg)
        nt, nm = len(b.train), len(self.mod)
        bloque = nt + nm
        pares = list(itertools.combinations(gens, 2))
        idxs, evals = [], []
        for a, c in pares:
            falsas = np.concatenate([b.idx_gen[g] for g in gens if g not in (a, c)])
            k = min(int(round(frac * len(falsas))), len(self.mod_ent))
            reales = np.r_[b.reales_ent[:len(falsas) - k], nt + self.mod_ent[:k]]
            ix = np.r_[reales, falsas]
            idxs.append(np.concatenate([ix + q * bloque for q in range(len(conds))]))
            evals.append(np.r_[b.reales_val, nt + self.mod_val, b.idx_gen[a], b.idx_gen[c]])
        n_f = len(idxs[0]) // (2 * len(conds))
        y = np.tile(np.r_[np.zeros(n_f), np.ones(n_f)], len(conds))
        probs = []
        for r, cab in miembros:
            X = self._bloques(r, conds)
            ce = conds[-1] if jpeg_eval is None else ("original", jpeg_eval or None)
            Xe = np.concatenate([b.matriz(r, "train", *ce), self.matriz(r, *ce)])
            probs.append(B._logistica_pares(X, idxs, evals, y, cab, Xe))
        probs = np.mean(probs, 0)
        if umbrales is not None:
            return {u: self._puntuar(probs, pares, u) for u in umbrales}
        return self._puntuar(probs, pares, umbral)

    def _puntuar(self, probs, pares, umbral):
        b = self.b
        nr, nv = len(b.reales_val), len(self.mod_val)
        acc_in, acc_mod, fp_mod, fp_in, det = [], [], [], [], []
        fuentes = self.mod.fuente.to_numpy()[self.mod_val]
        fp_f = {f: [] for f in FUENTES}
        for i, (a, c) in enumerate(pares):
            p = probs[i]
            p_in, p_mod = p[:nr], p[nr:nr + nv]
            na = len(b.idx_gen[a])
            for pv in (p[nr + nv:nr + nv + na], p[nr + nv + na:]):
                acc_in.append(B._metricas(p_in, pv, umbral)[0])
                # 1:1 con reales modernas (mezcla fija de las dos fuentes)
                acc_mod.append(B._metricas(p_mod, pv, umbral)[0])
                det.append(np.mean(pv >= umbral))
            fp_in.append(np.mean(p_in >= umbral))
            fp_mod.append(np.mean(p_mod >= umbral))
            for f in FUENTES:
                fp_f[f].append(np.mean(p_mod[fuentes == f] >= umbral))
        s = {"acc": float(np.mean(acc_in)), "acc_mod": float(np.mean(acc_mod)),
             "real_ok_imagenet": 1 - float(np.mean(fp_in)), "real_ok_mod": 1 - float(np.mean(fp_mod)),
             "falsa_ok": float(np.mean(det))}
        for f in FUENTES:
            s[f"real_ok_{f}"] = 1 - float(np.mean(fp_f[f]))
        s["puntuacion"] = (s["acc"] + s["acc_mod"]) / 2
        return s

    def entrenamiento(self, rasgo, idx_tiny, y_tiny, idx_mod, jpeg=B.MEZCLA):
        """Rasgos para el modelo final: idx_tiny del train de Tiny-GenImage mas reales modernas."""
        conds = B._condiciones(jpeg)
        X = np.concatenate([np.concatenate([self.b.matriz(rasgo, "train", pe, c)[idx_tiny],
                                            self.matriz(rasgo, pe, c)[idx_mod]]) for pe, c in conds])
        y = np.r_[y_tiny, np.zeros(len(idx_mod))]
        return X, np.tile(y, len(conds))
