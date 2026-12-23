"""Entrena el detector de la app y de la API con los datos ampliados (ver src/detector_ia/ampliado.py).

Falsas: los siete generadores de Tiny-GenImage (train) y las falsas recientes de
entrenamiento y validacion (nunca las de prueba ni las familias reservadas para la
prueba). Reales: tantas como falsas, de ImageNet, Unsplash/COCO y Open Images
(entrenamiento y validacion). Cada grupo con sus condiciones (CONDS).

    python scripts/entrenar_ampliado.py --config "..." --umbral 0.3 --frac-mod 0.25 --frac-oi 0.25
"""
import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from detector_ia import ampliado as A, busqueda as B, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import Detector  # noqa: E402
from evaluar_final import leer_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--umbral", type=float, required=True)
    ap.add_argument("--frac-mod", type=float, default=0.25)
    ap.add_argument("--frac-oi", type=float, default=0.25)
    ap.add_argument("--platt", type=float, nargs=2, metavar=("A", "B"), help="calibracion elegida en validacion")
    ap.add_argument("--franja", type=float, nargs=2, metavar=("BAJO", "ALTO"), help="franja dudosa elegida en validacion")
    ap.add_argument("--nombre", default="ensemble CLIP ViT-L/14 (datos ampliados y cadena web)")
    ap.add_argument("--destino", default=str(RAIZ / "modelos" / "detector_ampliado.pt"))
    args = ap.parse_args()

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    rng = np.random.default_rng(cfg["semilla"])
    gen = b.train.generador.to_numpy()
    falsas = np.flatnonzero(gen != REAL)
    reales = rng.permutation(np.flatnonzero(gen == REAL))
    nf = np.r_[ba.nf_ent, ba.nf_val_vistas, ba.nf_val_nuevas]
    mod = rng.permutation(np.r_[ba.bm.mod_ent, ba.bm.mod_val])
    oi = rng.permutation(np.r_[ba.oi_ent, ba.oi_val])
    k_in, k_mod, k_oi = A.reparto_reales(len(falsas) + len(nf), args.frac_mod, args.frac_oi, len(reales), len(mod), len(oi))
    print(f"Falsas: {len(falsas)} Tiny-GenImage + {len(nf)} recientes; reales: {k_in} ImageNet, {k_mod} Unsplash/COCO, {k_oi} Open Images")
    miembros = leer_config(args.config)
    entrenados = []
    for r, cab in miembros:
        X, y = A.datos_entrenamiento(ba, r, A.CONDS, reales[:k_in], falsas, mod[:k_mod], oi[:k_oi], nf)
        entrenados.append((r, sonda.crear(cab).fit(X, y)))
        print("entrenado", r, X.shape, flush=True)
    Detector.guardar(args.destino, args.nombre, entrenados, cfg["frecuencia"]["lado"], args.umbral,
                     calibracion={"a": args.platt[0], "b": args.platt[1]} if args.platt else None,
                     franja=tuple(args.franja) if args.franja else None)
    print("Guardado", args.destino)
