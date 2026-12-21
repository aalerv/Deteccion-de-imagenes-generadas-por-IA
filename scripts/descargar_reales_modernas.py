"""Descarga reales modernas para entrenar: fotos de Unsplash (Lite Dataset) y COCO 2017 val.

- Unsplash Lite Dataset: la licencia de la version Lite permite descargar las
  fotos y usarlas para entrenar modelos (TERMS.md del propio paquete). Se toman
  solo fotos con marca de camara en el EXIF (fotografias, no ilustraciones),
  a 1536 px de lado mayor en JPEG calidad 85 (servidor de imagenes de Unsplash).
- COCO 2017 val (5.000 fotos de Flickr con licencias Creative Commons).

Ninguna fuente es OpenFake ni Pexels, para que la prueba de eval_modernos
siga siendo externa. Las imagenes no se suben al repositorio.

    python scripts/descargar_reales_modernas.py --unsplash 9000
"""
import argparse
import concurrent.futures as cf
import hashlib
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
DEST = RAIZ / "data" / "reales_modernas"
IMG = DEST / "Real"  # bajo "Real" para que la recompresion previa las trate como reales
DESC = DEST / "descargas"


def bajar(fila, carpeta):
    ruta = carpeta / f"{fila.photo_id}.jpg"
    if ruta.exists() and ruta.stat().st_size > 10_000:
        return ruta
    url = f"{fila.photo_image_url}?w=1536&fm=jpg&q=85"
    for _ in range(3):
        try:
            r = requests.get(url, timeout=60)
            if r.ok and r.headers.get("content-type", "").startswith("image/"):
                ruta.write_bytes(r.content)
                return ruta
        except requests.RequestException:
            pass
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--unsplash", type=int, default=9000)
    ap.add_argument("--hilos", type=int, default=16)
    ap.add_argument("--desde", type=int, default=0, help="saltar las primeras N de la mezcla (ya bajadas)")
    ap.add_argument("--carpeta", default="unsplash")
    args = ap.parse_args()

    fotos = pd.read_csv(DESC / "unsplash_lite" / "photos.tsv000", sep="\t", quoting=3, low_memory=False)
    fotos = fotos[fotos.exif_camera_make.notna() & (fotos.exif_camera_make.astype(str).str.strip() != "")]
    fotos = fotos.sample(frac=1, random_state=0).iloc[args.desde:args.desde + args.unsplash]
    carpeta = IMG / args.carpeta
    carpeta.mkdir(parents=True, exist_ok=True)
    ok = 0
    with cf.ThreadPoolExecutor(args.hilos) as ex:
        for i, r in enumerate(ex.map(lambda f: bajar(f, carpeta), fotos.itertuples())):
            ok += r is not None
            if i % 500 == 0:
                print(f"unsplash {i}/{len(fotos)} ok {ok}", flush=True)
    print(f"unsplash: {ok} fotos", flush=True)

    coco = IMG / "coco"
    if not coco.exists():
        with zipfile.ZipFile(DESC / "coco_val2017.zip") as z:
            z.extractall(DEST)
        (DEST / "val2017").rename(coco)
    print(f"coco: {len(list(coco.glob('*.jpg')))} fotos", flush=True)
