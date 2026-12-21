"""Descarga fotos reales de Open Images V4 (validacion): fotos de Flickr con licencia CC BY 2.0.

Se toman al azar (semilla fija) del CSV oficial y se bajan del espejo publico
de S3. Destino: data/reales_modernas/Real/openimages (fuera del repositorio).

    python scripts/descargar_openimages.py --n 15000
"""
import argparse
import concurrent.futures as cf
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
CSV = RAIZ / "data" / "reales_modernas" / "descargas" / "openimages_val.csv"
DEST = RAIZ / "data" / "reales_modernas" / "Real" / "openimages"


def bajar(i):
    ruta = DEST / f"{i}.jpg"
    if ruta.exists() and ruta.stat().st_size > 5000:
        return True
    for _ in range(3):
        try:
            r = requests.get(f"https://open-images-dataset.s3.amazonaws.com/validation/{i}.jpg", timeout=60)
            if r.ok and r.content[:2] == b"\xff\xd8":
                ruta.write_bytes(r.content)
                return True
        except requests.RequestException:
            pass
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15000)
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ids = pd.read_csv(CSV).ImageID.sample(frac=1, random_state=0).head(args.n).tolist()
    ok = 0
    with cf.ThreadPoolExecutor(16) as ex:
        for k, r in enumerate(ex.map(bajar, ids)):
            ok += r
            if k % 1000 == 0:
                print(k, ok, flush=True)
    print("openimages:", ok, flush=True)
