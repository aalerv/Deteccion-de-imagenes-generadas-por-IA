"""Piloto de LoRA frente a la sonda lineal en un par de validacion.

Entrena sin dos generadores (por defecto Midjourney y ADM) y valida con ellos
frente a las 2.000 reales de validacion, con los archivos originales y con doble
JPEG. Compara con las sondas sobre los mismos datos. Solo usa la particion train.

    python scripts/piloto_lora.py --epocas 3
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import busqueda as B, lora, sonda  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fuera", nargs=2, default=["Midjourney", "ADM"])
    ap.add_argument("--epocas", type=int, default=3)
    ap.add_argument("--rango", type=int, default=8)
    ap.add_argument("--desde", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--p_reducir", type=float, default=0.3)
    args = ap.parse_args()

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    tr = b.train
    falsas = np.concatenate([b.idx_gen[g] for g in b.gens if g not in args.fuera])
    idx = np.r_[b.reales_ent[:len(falsas)], falsas]
    y = np.r_[np.zeros(len(falsas)), np.ones(len(falsas))].astype(np.float32)
    ev = np.r_[b.reales_val, b.idx_gen[args.fuera[0]], b.idx_gen[args.fuera[1]]]
    nr, na = len(b.reales_val), len(b.idx_gen[args.fuera[0]])

    def informe(nombre, probs):
        filas = []
        for cond, p in probs.items():
            a = B._metricas(p[:nr], p[nr:nr + na])[0]
            c = B._metricas(p[:nr], p[nr + na:])[0]
            filas.append(f"{cond}: {args.fuera[0]} {a:.4f} {args.fuera[1]} {c:.4f} media {(a + c) / 2:.4f}")
        print(f"{nombre:28s} | " + " | ".join(filas), flush=True)
        return probs

    conds = {"original": None, "doble": B.JPEG_DOBLE}
    sondas = {}
    for r, C in (("clip_L14q:c13", 1e-4), ("clip_L14q_recorte:cp13-23m", 3e-4)):
        m = sonda.crear({"C": C, "tipo": "logistica"}).fit(*b.entrenamiento(r, idx, y, B.MEZCLA))
        sondas[r] = informe(f"sonda {r}", {c: m.predict_proba(b.matriz(r, "train", "original", j)[ev])
                                           for c, j in conds.items()})
    ens = {c: (sondas["clip_L14q:c13"][c] + sondas["clip_L14q_recorte:cp13-23m"][c]) / 2 for c in conds}
    informe("ensemble de sondas", ens)

    t0 = time.time()
    m = lora.entrenar(tr.ruta.to_numpy()[idx], y, epocas=args.epocas, rango=args.rango, desde=args.desde,
                      lr=args.lr, p_reducir=args.p_reducir)
    pl = informe(f"LoRA ({(time.time() - t0) / 60:.0f} min)",
                 {c: lora.predecir(m, tr.ruta.to_numpy()[ev], j) for c, j in conds.items()})
    informe("LoRA + sonda recorte", {c: (pl[c] + sondas["clip_L14q_recorte:cp13-23m"][c]) / 2 for c in conds})
    informe("LoRA + dos sondas", {c: (pl[c] + sondas["clip_L14q:c13"][c] + sondas["clip_L14q_recorte:cp13-23m"][c]) / 3
                                  for c in conds})
