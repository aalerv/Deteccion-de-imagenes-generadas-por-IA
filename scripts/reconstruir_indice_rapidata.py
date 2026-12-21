"""Reconstruye data/falsas_modernas/indice.csv a partir de los archivos en disco.

Hace falta porque un apagado del portatil durante la descarga dejo el indice a
medias. El nombre del modelo se recupera de la carpeta (slug) y, cuando esta en
el indice parcial, se usa el nombre original.
"""
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DEST = RAIZ / "data" / "falsas_modernas"
APARTE = {"midjourney_6", "dall_e_3", "_cache"}

if __name__ == "__main__":
    previo = pd.read_csv(DEST / "indice.csv") if (DEST / "indice.csv").exists() else pd.DataFrame()
    nombres = dict(zip(previo.slug, previo.modelo)) if len(previo) else {}
    filas = []
    for carpeta in sorted(p for p in DEST.iterdir() if p.is_dir() and p.name not in APARTE):
        for f in sorted(carpeta.iterdir()):
            datos = f.read_bytes()
            try:
                with Image.open(f) as im:
                    im.load()
                    fmt, (w, h) = im.format, im.size
            except Exception:
                print("dañada, se ignora:", f)
                continue
            filas.append({"ruta": f"{carpeta.name}/{f.name}", "modelo": nombres.get(carpeta.name, carpeta.name.replace("_", " ")),
                          "slug": carpeta.name, "formato": fmt, "ancho": w, "alto": h,
                          "sha256": hashlib.sha256(datos).hexdigest(), "prompt": "", "tags": "", "parquet": ""})
    df = pd.DataFrame(filas).drop_duplicates("sha256")
    df.to_csv(DEST / "indice.csv", index=False)
    print(len(df), "imagenes,", df.slug.nunique(), "modelos")
