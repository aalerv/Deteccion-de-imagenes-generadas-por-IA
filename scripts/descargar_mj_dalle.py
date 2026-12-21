"""Falsas de Midjourney 6 (Photoroom/midjourney-v6-recap, MIT) y DALL-E 3
(ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions, MIT).

Se guardan los bytes originales en data/falsas_modernas/<midjourney_6|dall_e_3>/
con su propio indice (indice_mj_dalle.csv).

    python scripts/descargar_mj_dalle.py --mj 2 --dalle 1 --max 6000
"""
import argparse
import hashlib
import io
import tarfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DEST = RAIZ / "data" / "falsas_modernas"


def guardar(filas, vistos, datos, modelo, slug, origen):
    h = hashlib.sha256(datos).hexdigest()
    if h in vistos:
        return False
    try:
        with Image.open(io.BytesIO(datos)) as pil:
            fmt, (w, hh) = pil.format, pil.size
    except Exception:
        return False
    ext = {"JPEG": "jpg", "PNG": "png", "WEBP": "webp"}.get(fmt, (fmt or "bin").lower())
    (DEST / slug).mkdir(parents=True, exist_ok=True)
    archivo = DEST / slug / f"{h[:16]}.{ext}"
    archivo.write_bytes(datos)
    vistos.add(h)
    filas.append({"ruta": f"{slug}/{archivo.name}", "modelo": modelo, "slug": slug, "formato": fmt,
                  "ancho": w, "alto": hh, "sha256": h, "prompt": "", "tags": "", "parquet": origen})
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mj", type=int, default=2)
    ap.add_argument("--dalle", type=int, default=1)
    ap.add_argument("--max", type=int, default=6000)
    args = ap.parse_args()
    ruta_ind = DEST / "indice_mj_dalle.csv"  # aparte del de Rapidata (se descargan a la vez)
    cache = str(DEST / "_cache")
    for k in range(args.mj):
        f = f"train_{k:03d}.parquet"
        local = hf_hub_download("Photoroom/midjourney-v6-recap", f, repo_type="dataset", cache_dir=cache)
        pf = pq.ParquetFile(local)
        print(f, pf.schema_arrow, flush=True)
        filas = pd.read_csv(ruta_ind).to_dict("records") if ruta_ind.exists() else []
        vistos = {x["sha256"] for x in filas}
        n = sum(x["slug"] == "midjourney_6" for x in filas)
        col = [c for c in pf.schema_arrow.names if "image" in c.lower() or "jpg" in c.lower() or "png" in c.lower()][0]
        for lote in pf.iter_batches(columns=[col], batch_size=256):
            for v in lote.column(0).to_pylist():
                datos = v.get("bytes") if isinstance(v, dict) else v
                if datos and n < args.max:
                    n += guardar(filas, vistos, datos, "Midjourney 6", "midjourney_6", f)
        pd.DataFrame(filas).to_csv(ruta_ind, index=False)
        del pf  # cerrar el parquet antes de borrarlo (Windows)
        Path(local).unlink(missing_ok=True)
        print("midjourney_6", n, flush=True)
        if n >= args.max:
            break
    for k in range(args.dalle):
        f = f"data/data-{k + 1:06d}.tar"
        local = hf_hub_download("ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions", f,
                                repo_type="dataset", cache_dir=cache)
        filas = pd.read_csv(ruta_ind).to_dict("records")
        vistos = {x["sha256"] for x in filas}
        n = sum(x["slug"] == "dall_e_3" for x in filas)
        with tarfile.open(local) as tar:
            for m in tar:
                if n >= args.max:
                    break
                if m.isfile() and m.name.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    n += guardar(filas, vistos, tar.extractfile(m).read(), "DALL-E 3", "dall_e_3", f)
        pd.DataFrame(filas).to_csv(ruta_ind, index=False)
        Path(local).unlink(missing_ok=True)
        print("dall_e_3", n, flush=True)
