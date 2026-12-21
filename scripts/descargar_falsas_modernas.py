"""Descarga falsas de generadores recientes para entrenar y validar.

Fuente principal: Rapidata/text-to-image-human-feedback-benchmark (CC BY 4.0),
pares de imagenes de unos 60 modelos de 2024-2026 (FLUX.2, Imagen 4, GPT Image,
Seedream, Qwen-Image, Ideogram, Recraft, nano-banana...). Se bajan ficheros
parquet al azar (semilla fija), se guardan las imagenes tal cual (mismos bytes)
y se borra el parquet. Indice: data/falsas_modernas/indice.csv.

    python scripts/descargar_falsas_modernas.py --ficheros 24
"""
import argparse
import hashlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DEST = RAIZ / "data" / "falsas_modernas"
REPO = "Rapidata/text-to-image-human-feedback-benchmark"


def slug(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", t.lower()).strip("_")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ficheros", type=int, default=24)
    ap.add_argument("--inicio", type=int, default=0, help="saltar los primeros de la permutacion")
    args = ap.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    ruta_ind = DEST / "indice.csv"
    filas = pd.read_csv(ruta_ind).to_dict("records") if ruta_ind.exists() else []
    vistos = {f["sha256"] for f in filas}
    orden = np.random.default_rng(0).permutation(1000)[args.inicio:args.inicio + args.ficheros]
    for k, n in enumerate(orden):
        nombre = f"data/train-{n:05d}.parquet"
        local = hf_hub_download(REPO, nombre, repo_type="dataset", cache_dir=str(DEST / "_cache"))
        t = pq.read_table(local, columns=["prompt", "prompt_tags", "image1", "image2", "model1", "model2"]).to_pandas()
        nuevas = 0
        for _, r in t.iterrows():
            for im, modelo in ((r.image1, r.model1), (r.image2, r.model2)):
                datos = im["bytes"] if isinstance(im, dict) else im
                if datos is None:
                    continue
                h = hashlib.sha256(datos).hexdigest()
                if h in vistos:
                    continue
                try:
                    with Image.open(io.BytesIO(datos)) as pil:
                        fmt, (w, hh) = pil.format, pil.size
                except Exception:
                    continue
                ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt, (fmt or "bin").lower())
                carpeta = DEST / slug(modelo)
                carpeta.mkdir(exist_ok=True)
                archivo = carpeta / f"{h[:16]}.{ext}"
                archivo.write_bytes(datos)
                vistos.add(h)
                nuevas += 1
                filas.append({"ruta": str(archivo.relative_to(DEST)).replace("\\", "/"), "modelo": modelo,
                              "slug": slug(modelo), "formato": fmt, "ancho": w, "alto": hh, "sha256": h,
                              "prompt": r.prompt, "tags": "|".join(r.prompt_tags if r.prompt_tags is not None else []),
                              "parquet": nombre})
        Path(local).unlink(missing_ok=True)
        pd.DataFrame(filas).to_csv(ruta_ind, index=False)
        print(f"{k + 1}/{len(orden)} {nombre}: {nuevas} nuevas, total {len(filas)}", flush=True)
