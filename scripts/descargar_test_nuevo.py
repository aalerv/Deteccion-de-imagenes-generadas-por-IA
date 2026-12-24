"""Test nuevo (ronda F1): fuentes de reales y generadores que no se han usado nunca, ni para entrenar ni para elegir.

Reales:
  - flickr30k: fotos de Flickr (nlphuji/flickr30k, anteriores a 2015). Se comprueba que no repiten fotos de COCO
    ni de Open Images con un hash perceptual (scripts/duplicados_test_nuevo.py).
  - wikiart:   pinturas y dibujos hechos por personas (huggan/wikiart, licencia no indicada en la ficha; solo se
    usan para medir y no se redistribuyen). Se comprueba contra WIT del mismo modo.
Falsas (ninguna de estas familias esta en Rapidata, Midjourney/DALL-E ni Tiny-GenImage):
  - kandinsky22: Kandinsky 2.2 (diffusers-parti-prompts/kandinsky-2-2)
  - wuerstchen:  Wuerstchen (diffusers-parti-prompts/wuerstchen)
  - kandinsky3:  Kandinsky 3 (Kyleyee/fake_kandinsky3_12k), unos grupos de filas
  - kolors:      Kolors (krishnakalyan3/kolors-20k), unos grupos de filas

Se leen solo las partes necesarias de cada fichero remoto (HfFileSystem). Bytes originales en data/test_nuevo/.

    python scripts/descargar_test_nuevo.py
"""
import hashlib
import io
import random
import sys
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "data" / "test_nuevo"
EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}
fs = HfFileSystem()


def guardar(datos, fuente, etiqueta, filas, extra=None):
    try:
        im = Image.open(io.BytesIO(datos))
        fmt, (w, h) = im.format, im.size
        if fmt not in EXT or min(w, h) < 128:
            return
        im.convert("RGB").load()
    except Exception:
        return
    sha = hashlib.sha256(datos).hexdigest()
    ruta = DESTINO / fuente / f"{sha[:16]}{EXT[fmt]}"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)
    filas.append({"ruta": f"{fuente}/{ruta.name}", "fuente": fuente, "etiqueta": etiqueta, "sha256": sha,
                  "formato": fmt, "ancho": w, "alto": h, **(extra or {})})


def _b(v):
    return v.get("bytes") if isinstance(v, dict) else v


def ya_bajada(fuente, etiqueta, filas, n):
    """Si la fuente ya esta en disco (descarga anterior interrumpida), la registra sin volver a bajarla."""
    d = DESTINO / fuente
    fs_ = sorted(d.glob("*.*")) if d.exists() else []
    if len(fs_) < n:
        return False
    for f in fs_:
        datos = f.read_bytes()
        im = Image.open(io.BytesIO(datos))
        filas.append({"ruta": f"{fuente}/{f.name}", "fuente": fuente, "etiqueta": etiqueta,
                      "sha256": hashlib.sha256(datos).hexdigest(), "formato": im.format,
                      "ancho": im.size[0], "alto": im.size[1]})
    print(fuente, "ya en disco", len(fs_), flush=True)
    return True


def desde_parquet(ruta, fuente, col, grupos, n, etiqueta, filas, minimo=None):
    if ya_bajada(fuente, etiqueta, filas, minimo or n):
        return
    f = pq.ParquetFile(fs.open(ruta))
    k = 0
    for g in [g for g in grupos if g < f.metadata.num_row_groups]:
        t = f.read_row_group(g, columns=[col]).to_pydict()[col]
        for v in t:
            v = v[0] if isinstance(v, list) and v else v  # parti-prompts guarda una lista de imagenes
            if k < n and _b(v):
                guardar(_b(v), fuente, etiqueta, filas); k += 1
        print(fuente, k, flush=True)
        if k >= n:
            break


if __name__ == "__main__":
    filas = []
    if not ya_bajada("flickr30k", 0, filas, 1000):
      z = zipfile.ZipFile(fs.open("datasets/nlphuji/flickr30k/flickr30k-images.zip", block_size=2**18))  # lecturas cortas: solo cada foto
      nombres = [n for n in z.namelist() if n.startswith("flickr30k-images/") and n.endswith(".jpg")]
      random.Random(0).shuffle(nombres)
      for i, n in enumerate(nombres[:1200]):
          try:
              guardar(z.read(n), "flickr30k", 0, filas, {"origen": n.split("/")[-1]})
          except Exception as e:
              print("fallo", n, e, flush=True)
          if i % 300 == 0:
              print("flickr30k", i, flush=True)
    desde_parquet("datasets/huggan/wikiart/data/train-00010-of-00072.parquet", "wikiart", "image", [0], 1200, 0, filas, 1000)
    desde_parquet("datasets/diffusers-parti-prompts/kandinsky-2-2/data/train-00000-of-00001-69a24a8d24b60482.parquet",
                  "kandinsky22", "images", range(17), 1700, 1, filas, 1500)
    pw = [p for p in fs.ls("datasets/diffusers-parti-prompts/wuerstchen/data", detail=False) if p.endswith(".parquet")][0]
    desde_parquet(pw, "wuerstchen", "images", range(100), 1700, 1, filas, 1500)
    desde_parquet("datasets/Kyleyee/fake_kandinsky3_12k/data/train-00001-of-00004.parquet", "kandinsky3", "image",
                  [0, 10, 20, 30], 300, 1, filas)
    desde_parquet("datasets/krishnakalyan3/kolors-20k/data/train-00007-of-00065.parquet", "kolors", "image",
                  [0, 1], 160, 1, filas)
    d = pd.DataFrame(filas)
    d.to_csv(DESTINO / "indice.csv", index=False)
    print(d.groupby(["fuente", "formato"]).size())
