"""Adapta el detector a video sin tocar el de imagenes, con dos metodos y sin fugas.

1. Umbral recalibrado: la misma probabilidad del detector de imagenes, con un
   umbral elegido en videos de calibracion.
2. Sonda de video: las mismas capas de CLIP (rasgos congelados, media de los
   fotogramas de cada video) con una regresion logistica nueva entrenada con videos.

Particion: las 100 acciones de DeepAction se reparten al azar en dos mitades;
se calibra o entrena con una mitad y se evalua con la otra (y al reves), con
10 reparticiones distintas. En el protocolo por generador, el generador evaluado
no se usa nunca para calibrar ni entrenar. Prueba siempre 1:1.

    python video/adaptar.py            (usa los videos igualados de evaluar.py)
    python video/adaptar.py --guardar  (entrena la sonda final con todos y la guarda)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_ia  # noqa: E402
from evaluar import GENERADORES, REAL  # noqa: E402


DATOS = Path("data/video")
CS = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
REPARTOS = 10
SEMILLA_FINAL = 0
UMBRAL = float(torch.load(video_ia.RAIZ / "modelos" / "detector.pt", map_location="cpu", weights_only=False).get("umbral", 0.5))


@torch.no_grad()
def rasgos(condicion: str = "igualado", n: int = video_ia.N_FOTOGRAMAS) -> tuple[pd.DataFrame, dict]:
    cache = DATOS / f"rasgos_{condicion}_{n}.npz"
    m = pd.read_csv("video/resultados/muestra.csv")
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return m, {k: z[k] for k in z.files}
    det = video_ia.DetectorVideo().det
    raiz = DATOS / f"_igualados_{n}" if condicion == "igualado" else DATOS / "deepaction"
    sel = [r for r, _ in det.miembros]
    X = {r: [] for r in sel}
    for i, ruta in enumerate(m.ruta):
        ims = video_ia.fotogramas(raiz / ruta, n)
        for r, v in video_ia.rasgos_video(det, ims).items():
            X[r].append(v)
        if (i + 1) % 100 == 0:
            print(f"  rasgos {i + 1}/{len(m)}", flush=True)
    X = {r: np.stack(v).astype(np.float32) for r, v in X.items()}
    np.savez(cache, **X)
    return m, X


def metricas(y, p, umbral) -> dict:
    pred = (p >= umbral).astype(int)
    return {"acc": float(np.mean(pred == y)), "f1": f1_score(y, pred, zero_division=0), "auc": roc_auc_score(y, p),
            "acc_real": float(np.mean(pred[y == 0] == 0)), "acc_falsa": float(np.mean(pred[y == 1] == 1))}


def equilibrar(idx_real, idx_falsa, rng):
    k = min(len(idx_real), len(idx_falsa))
    return np.r_[rng.choice(idx_real, k, replace=False), rng.choice(idx_falsa, k, replace=False)]


def umbral_optimo(y, p) -> float:
    cand = np.unique(p)
    accs = [np.mean((p >= t) == y) for t in cand]
    return float(cand[int(np.argmax(accs))])


def sonda(Xtr, ytr, grupos):
    """Regresion logistica estandarizada; C elegido por validacion cruzada agrupada por accion."""
    gkf = GroupKFold(5)
    mejor, mejor_c = -1, CS[0]
    for c in CS:
        accs = []
        for a, b in gkf.split(Xtr, ytr, grupos):
            mod = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=3000, class_weight="balanced"))
            mod.fit(Xtr[a], ytr[a])
            accs.append(np.mean(mod.predict(Xtr[b]) == ytr[b]))
        if np.mean(accs) > mejor:
            mejor, mejor_c = np.mean(accs), c
    mod = make_pipeline(StandardScaler(), LogisticRegression(C=mejor_c, max_iter=3000, class_weight="balanced"))
    return mod.fit(Xtr, ytr), mejor_c


def guardar(m, X):
    """Sonda final con los 700 videos, para usarla en detectar_video.py."""
    import joblib
    y = (m.fuente != REAL).to_numpy().astype(int)
    rng = np.random.default_rng(SEMILLA_FINAL)
    tr = equilibrar(np.where(y == 0)[0], np.where(y == 1)[0], rng)
    sondas = {}
    for r, Xr in X.items():
        mod, c = sonda(Xr[tr], y[tr], m.clase.astype(int).to_numpy()[tr])
        sondas[r] = mod
        print(f"  {r}: C={c}")
    video_ia.SONDA.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"sondas": sondas, "umbral": 0.5, "condicion": "igualado",
                 "fotogramas": video_ia.N_FOTOGRAMAS, "datos": "DeepAction v1, muestra de evaluar.py"}, video_ia.SONDA)
    print(f"guardada en {video_ia.SONDA}")


def main():
    m, X = rasgos()
    if "--guardar" in sys.argv:
        return guardar(m, X)
    vids = pd.read_csv("video/resultados/videos_igualado.csv").set_index("ruta").loc[m.ruta]
    p_img = vids["media"].to_numpy()
    y = (m.fuente != REAL).to_numpy().astype(int)
    clase = m.clase.astype(int).to_numpy()
    fuente = m.fuente.to_numpy()
    clases = np.unique(clase)
    filas = []
    for rep in range(REPARTOS):
        rng = np.random.default_rng(100 + rep)
        mitad = rng.permutation(clases)[: len(clases) // 2]
        en_a = np.isin(clase, mitad)
        for cal, pru in [(en_a, ~en_a), (~en_a, en_a)]:
            for gen in GENERADORES + ["conjunto"]:
                # entrenamiento/calibracion: reales de una mitad y falsas de los otros generadores
                tr_f = cal & (fuente != REAL) & ((fuente != gen) if gen != "conjunto" else True)
                tr = equilibrar(np.where(cal & (fuente == REAL))[0], np.where(tr_f)[0], rng)
                if gen == "conjunto":  # prueba: falsas de todos los generadores, repartidas por igual
                    reales_te = np.where(pru & (fuente == REAL))[0]
                    cuota = int(np.ceil(len(reales_te) / len(GENERADORES)))
                    fal = np.concatenate([rng.permutation(np.where(pru & (fuente == g))[0])[:cuota] for g in GENERADORES])
                    te = equilibrar(reales_te, fal, rng)
                else:
                    te = equilibrar(np.where(pru & (fuente == REAL))[0], np.where(pru & (fuente == gen))[0], rng)
                base = {"reparto": rep, "generador": gen, "n_prueba": len(te)}
                filas.append({**base, "metodo": "imagen_umbral_0.35",
                              **metricas(y[te], p_img[te], UMBRAL)})
                t = umbral_optimo(y[tr], p_img[tr])
                filas.append({**base, "metodo": "imagen_umbral_recalibrado", "umbral": t,
                              **metricas(y[te], p_img[te], t)})
                probs = []
                for r, Xr in X.items():
                    mod, c = sonda(Xr[tr], y[tr], clase[tr])
                    probs.append(mod.predict_proba(Xr[te])[:, 1])
                filas.append({**base, "metodo": "sonda_video", **metricas(y[te], np.mean(probs, 0), 0.5)})
        print(f"reparto {rep + 1}/{REPARTOS}", flush=True)
    t = pd.DataFrame(filas)
    t.to_csv("video/resultados/adaptacion_detalle.csv", index=False)
    res = t.groupby(["metodo", "generador"], sort=False)[["acc", "f1", "auc", "acc_real", "acc_falsa", "n_prueba"]].mean()
    res.round(3).to_csv("video/resultados/adaptacion.csv")
    print(res.round(3).to_string())


if __name__ == "__main__":
    main()
