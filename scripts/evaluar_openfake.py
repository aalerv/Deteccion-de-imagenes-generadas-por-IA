"""Mide un detector guardado con OpenFake usando las mismas funciones de eval_modernos/evaluar.py.

No toca los archivos de eval_modernos: escribe en resultados/openfake/<nombre>_*.csv.

    python scripts/evaluar_openfake.py --modelo modelos/detector_general.pt --nombre general
"""
import argparse
import importlib.util
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
spec = importlib.util.spec_from_file_location("ev", RAIZ / "eval_modernos" / "evaluar.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", required=True)
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--lote", type=int, default=16)
    ap.add_argument("--condiciones", nargs="+", default=["original", "jpeg90"])
    args = ap.parse_args()
    salida = RAIZ / "resultados" / "openfake"
    salida.mkdir(parents=True, exist_ok=True)
    indice = pd.read_csv(ev.AQUI / "indice.csv")
    det = ev.Detector.cargar(args.modelo)
    print(f"detector {det.nombre}, umbral {det.umbral}", flush=True)
    ruta_p = salida / f"{args.nombre}_probabilidades.csv"
    probs = pd.read_csv(ruta_p) if ruta_p.exists() else indice[["row_id", "generador"]].copy()
    conds = {"original": (None, False), "jpeg90": (90, False), "max1mp": (None, True)}
    res = []
    for nombre in args.condiciones:
        jpeg, reducir = conds[nombre]
        if nombre not in probs:
            probs[nombre] = ev.probabilidades(det, indice, jpeg, args.lote, reducir)
            probs.to_csv(ruta_p, index=False)
        for reales, sub in [("laion+pexels", indice), ("laion", indice[indice.fuente != "pexels"]),
                            ("pexels", indice[indice.fuente != "laion"])]:
            t = ev.tabla(sub, probs.loc[sub.index, nombre].to_numpy(), det.umbral)
            t.insert(1, "condicion", nombre)
            t.insert(2, "reales", reales)
            res.append(t)
    res = pd.concat(res)
    res.to_csv(salida / f"{args.nombre}_resultados.csv", index=False, float_format="%.4f")
    print(res[res.generador == "TODOS"].round(3).to_string(index=False))
