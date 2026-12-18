"""Evalua el detector de imagenes sobre videos de DeepAction v1 (reales de Pexels frente a seis generadores).

    python video/evaluar.py --datos data/video/deepaction --condicion original
    python video/evaluar.py --datos data/video/deepaction --condicion igualado

Por cada generador: sus videos frente a los reales, 1:1. En "conjunto": tantos
falsos como reales, repartidos por igual entre generadores. Las puntuaciones
por fotograma se guardan, asi que repetir el resumen no vuelve a usar la GPU.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_ia  # noqa: E402

REAL = "Pexels"
GENERADORES = ["BDAnimateDiffLightning", "CogVideoX5B", "RunwayML", "StableDiffusion", "Veo", "VideoPoet"]
POR_GENERADOR = 100
SEMILLA = 0


def muestra(datos: Path) -> pd.DataFrame:
    filas = []
    rng = np.random.default_rng(SEMILLA)
    for fuente in [REAL] + GENERADORES:
        vids = sorted((datos / fuente).rglob("*.mp4"))
        if len(vids) > POR_GENERADOR:
            vids = [vids[i] for i in sorted(rng.choice(len(vids), POR_GENERADOR, replace=False))]
        filas += [{"fuente": fuente, "clase": v.parent.name, "ruta": str(v.relative_to(datos))} for v in vids]
    return pd.DataFrame(filas)


def puntuar(m: pd.DataFrame, datos: Path, condicion: str, salida: Path, n: int) -> pd.DataFrame:
    """Puntuacion por fotograma, con cache incremental en `salida`."""
    hecho = pd.read_csv(salida) if salida.exists() else pd.DataFrame(columns=["ruta"])
    pendientes = m[~m.ruta.isin(set(hecho.ruta))]
    if pendientes.empty:
        return hecho
    det = video_ia.DetectorVideo()
    tmp = salida.parent / f"_igualados_{n}"
    nuevas, t0 = [], time.time()
    for i, f in enumerate(pendientes.itertuples()):
        ruta = datos / f.ruta
        meta = video_ia.info(ruta)
        if condicion == "igualado":
            ruta = video_ia.igualar(ruta, tmp / f.ruta)
        ims = video_ia.fotogramas(ruta, n)
        probs = det.puntuar_fotogramas(ims)
        for k, p in enumerate(probs):
            nuevas.append({"ruta": f.ruta, "fuente": f.fuente, "fotograma": k, "prob": float(p),
                           "ancho": meta["ancho"], "alto": meta["alto"], "codec": meta["codec"],
                           "fps": meta["fps"], "duracion": meta["duracion"],
                           "ancho_fotograma": ims[k].width, "alto_fotograma": ims[k].height})
        if (i + 1) % 25 == 0 or i + 1 == len(pendientes):
            hecho = pd.concat([hecho, pd.DataFrame(nuevas)], ignore_index=True)
            hecho.to_csv(salida, index=False)
            nuevas = []
            print(f"  {condicion}: {i + 1}/{len(pendientes)} videos, {time.time() - t0:.0f} s", flush=True)
    return hecho


def metricas(p_real: np.ndarray, p_falsa: np.ndarray, umbral: float) -> dict:
    y = np.r_[np.zeros(len(p_real)), np.ones(len(p_falsa))]
    p = np.r_[p_real, p_falsa]
    pred = (p >= umbral).astype(int)
    return {"acc": float(np.mean(pred == y)), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p), "acc_real": float(np.mean(p_real < umbral)),
            "acc_falsa": float(np.mean(p_falsa >= umbral)), "n_real": len(p_real), "n_falsa": len(p_falsa)}


def resumir(fot: pd.DataFrame, umbral: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tabla por video (todas las agregaciones) y tabla de metricas."""
    vids = []
    for (ruta, fuente), g in fot.groupby(["ruta", "fuente"], sort=False):
        vids.append({"ruta": ruta, "fuente": fuente, **video_ia.agregar(g.prob.to_numpy(), umbral)})
    vids = pd.DataFrame(vids)
    rng = np.random.default_rng(SEMILLA)
    reales = vids[vids.fuente == REAL]
    n_real = len(reales)
    # conjunto 1:1: tantos falsos como reales, repartidos por igual entre generadores
    cuotas = [n_real // len(GENERADORES) + (i < n_real % len(GENERADORES)) for i in range(len(GENERADORES))]
    conj = pd.concat([vids[vids.fuente == g].iloc[sorted(rng.choice((vids.fuente == g).sum(), c, replace=False))]
                      for g, c in zip(GENERADORES, cuotas)])
    filas = []
    for ag in ["media", "mediana", "media_logit", "maximo", "voto"]:
        um = 0.5 if ag == "voto" else umbral  # voto: mayoria de fotogramas por encima del umbral
        for gen in GENERADORES + ["conjunto"]:
            falsas = conj if gen == "conjunto" else vids[vids.fuente == gen]
            filas.append({"agregacion": ag, "generador": gen,
                          **metricas(reales[ag].to_numpy(), falsas[ag].to_numpy(), um)})
    # nivel fotograma, como referencia (sin agregar)
    fr = fot[fot.fuente == REAL].prob.to_numpy()
    for gen in GENERADORES:
        ff = fot[fot.fuente == gen].prob.to_numpy()
        filas.append({"agregacion": "fotograma", "generador": gen, **metricas(fr, ff, umbral)})
    return vids, pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", default="data/video/deepaction")
    ap.add_argument("--condicion", choices=["original", "igualado"], default="original")
    ap.add_argument("--fotogramas", type=int, default=video_ia.N_FOTOGRAMAS)
    ap.add_argument("--salida", default="video/resultados")
    a = ap.parse_args()
    datos, sal = Path(a.datos), Path(a.salida)
    sal.mkdir(parents=True, exist_ok=True)
    cache = Path("data/video") / f"fotogramas_{a.condicion}_{a.fotogramas}.csv"
    cache.parent.mkdir(parents=True, exist_ok=True)
    m = muestra(datos)
    m.to_csv(sal / "muestra.csv", index=False)
    fot = puntuar(m, datos, a.condicion, cache, a.fotogramas)
    fot = fot[fot.ruta.isin(set(m.ruta))]
    import torch
    umbral = float(torch.load(video_ia.RAIZ / "modelos" / "detector.pt", map_location="cpu",
                              weights_only=False).get("umbral", 0.5))
    vids, tabla = resumir(fot, umbral)
    vids.to_csv(sal / f"videos_{a.condicion}.csv", index=False)
    tabla.to_csv(sal / f"metricas_{a.condicion}.csv", index=False)
    print(tabla[tabla.agregacion == video_ia.AGREGACION].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
