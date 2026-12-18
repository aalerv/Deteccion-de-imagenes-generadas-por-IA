"""Descarga un conjunto de prueba de generadores recientes (sobre todo 2024-2025) desde OpenFake (core/validation).

OpenFake (ComplexDataLab/OpenFake, licencia CC BY-NC 4.0) guarda las imagenes en
parquet de ~5 GB. Aqui se leen solo los grupos de filas que hacen falta: primero
las columnas de metadatos y, si el grupo tiene alguna imagen pendiente, la columna
de imagen. Los bytes se guardan tal cual, sin recomprimir.

Uso:
    python eval_modernos/descargar.py --por-generador 150
"""
import argparse
import csv
import hashlib
import io
import re
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

AQUI = Path(__file__).resolve().parent
DATOS = AQUI / "datos"
INDICE = AQUI / "indice.csv"
REPO = "ComplexDataLab/OpenFake"
REVISION = "v2.0"  # el corte del articulo; core no cambia en versiones menores

# Generadores buscados (nombre en la columna model de OpenFake).
GENERADORES = [
    "dalle-3", "midjourney-6", "flux-1.1-pro", "flux.1-dev", "flux.1-schnell", "sdxl",
    "sd-3.5", "imagen-3.0-002", "imagen-4.0", "gpt-image-1", "ideogram-3.0",
    "grok-2-image-1212", "playground-v2.5-1024px-aesthetic", "kolors-v1.0",
    "hidream-i1-full", "qwen-image", "seedream-v4.0", "chroma",
    "sd-1.5",  # referencia: familia que si aparece en el entrenamiento (GenImage)
]
ALIAS = {}


def normalizar(modelo: str) -> str:
    m = modelo.strip().lower()
    return ALIAS.get(m, m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--por-generador", type=int, default=150)
    ap.add_argument("--max-grupos", type=int, default=400)
    args = ap.parse_args()

    api, fs = HfApi(), HfFileSystem()
    rutas = sorted(f.path for f in api.list_repo_tree(REPO, "core", repo_type="dataset", revision=REVISION)
                   if f.path.startswith("core/validation-"))
    print(f"{len(rutas)} archivos de validacion", flush=True)

    hechos = {}
    filas = []
    if INDICE.exists():
        with open(INDICE, newline="", encoding="utf8") as f:
            filas = list(csv.DictReader(f))
        for r in filas:
            hechos[r["generador"]] = hechos.get(r["generador"], 0) + 1
    vistos = {r["row_id"] for r in filas}
    cupo = lambda g: args.por_generador * len(GENERADORES) if g == "real" else args.por_generador  # noqa: E731  (1:1 global)

    def pendiente(g):
        return hechos.get(g, 0) < cupo(g)

    modelos_vistos = {}
    grupos = 0
    t0 = time.time()
    # Recorre los archivos intercalando para no sesgar las reales hacia un solo archivo.
    for ruta in rutas:
        pf = pq.ParquetFile(fs.open(f"datasets/{REPO}@{REVISION}/{ruta}", block_size=2**20))
        for rg in range(pf.metadata.num_row_groups):
            if grupos >= args.max_grupos:
                break
            meta = pf.read_row_group(rg, columns=["label", "model", "row_id", "type", "release_date"]).to_pylist()
            for m in meta:
                k = m["model"] if m["label"] == "fake" else f"real:{m['model']}"
                modelos_vistos[k] = modelos_vistos.get(k, 0) + 1
            quiero = []
            for i, m in enumerate(meta):
                g = "real" if m["label"] == "real" else normalizar(m["model"])
                if (g == "real" or g in GENERADORES) and pendiente(g) and m["row_id"] not in vistos:
                    quiero.append((i, g))
            if not quiero:
                continue
            grupos += 1
            imgs = pf.read_row_group(rg, columns=["image"]).column("image").to_pylist()
            for i, g in quiero:
                if not pendiente(g):
                    continue
                b = imgs[i]["bytes"]
                try:
                    im = Image.open(io.BytesIO(b))
                    fmt, (w, h) = im.format, im.size
                except Exception as e:  # imagen ilegible
                    print("  ilegible", meta[i]["row_id"], e, flush=True)
                    continue
                ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt, (fmt or "bin").lower())
                carpeta = DATOS / g
                carpeta.mkdir(parents=True, exist_ok=True)
                nombre = re.sub(r"[^A-Za-z0-9_.-]", "_", meta[i]["row_id"]) + "." + ext
                (carpeta / nombre).write_bytes(b)
                filas.append({"generador": g, "fuente": meta[i]["model"], "label": meta[i]["label"],
                              "row_id": meta[i]["row_id"], "archivo": f"{g}/{nombre}", "formato": fmt,
                              "ancho": w, "alto": h, "sha256": hashlib.sha256(b).hexdigest(),
                              "release_date": meta[i]["release_date"], "parquet": ruta, "grupo": rg})
                vistos.add(meta[i]["row_id"])
                hechos[g] = hechos.get(g, 0) + 1
            with open(INDICE, "w", newline="", encoding="utf8") as f:
                w = csv.DictWriter(f, fieldnames=list(filas[0]))
                w.writeheader()
                w.writerows(filas)
            print(f"[{time.time()-t0:5.0f}s] {ruta.split('/')[-1]} g{rg}: " +
                  " ".join(f"{g}={hechos.get(g,0)}" for g in ["real"] + GENERADORES), flush=True)
            if not any(pendiente(g) for g in ["real"] + GENERADORES):
                break
        else:
            continue
        break
    print("modelos vistos en los grupos leidos:", flush=True)
    for k, v in sorted(modelos_vistos.items(), key=lambda x: -x[1]):
        print(f"  {k}: {v}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
