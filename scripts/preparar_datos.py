"""Extrae las imagenes de los parquet a disco sin recomprimirlas y crea data/indice.csv.

Se guardan los bytes originales (JPEG o PNG) porque recomprimir cambiaria
justo las huellas que el detector tiene que aprender.
"""
import argparse
import io
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]
# Orden de la etiqueta "generator" en la ficha del dataset.
GENERADORES = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
PARTICION = {"train": "train", "validation": "test"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--origen", default=str(RAIZ / "data" / "raw" / "data"))
    ap.add_argument("--destino", default=str(RAIZ / "data"))
    args = ap.parse_args()
    origen, destino = Path(args.origen), Path(args.destino)
    filas = []
    archivos = sorted(origen.glob("*.parquet"))
    if not archivos:
        raise SystemExit(f"No hay parquet en {origen}. Ejecuta antes scripts/descargar_datos.py")
    for archivo in archivos:
        split = next(s for s in PARTICION if archivo.name.startswith(s))
        part = PARTICION[split]
        tabla = pq.ParquetFile(archivo)
        for lote in tqdm(tabla.iter_batches(batch_size=256), desc=archivo.name):
            d = lote.to_pydict()
            for img, gen in zip(d["image"], d["generator"]):
                nombre_gen = GENERADORES[gen] if isinstance(gen, int) else str(gen)
                datos = img["bytes"]
                fmt = Image.open(io.BytesIO(datos)).format.lower()
                ext = {"jpeg": "jpg"}.get(fmt, fmt)
                i = len(filas)
                rel = Path("imagenes") / part / nombre_gen / f"{i:06d}.{ext}"
                (destino / rel).parent.mkdir(parents=True, exist_ok=True)
                (destino / rel).write_bytes(datos)
                filas.append({"ruta": rel.as_posix(), "particion": part, "generador": nombre_gen,
                              "etiqueta": int(nombre_gen != "Real"), "formato": ext})
    indice = pd.DataFrame(filas)
    indice.to_csv(destino / "indice.csv", index=False)
    print(indice.groupby(["particion", "generador", "formato"]).size().to_string())
