"""Descarga Tiny-GenImage desde Hugging Face a data/raw (unos 8,4 GB).

Dataset: https://huggingface.co/datasets/TheKernel01/Tiny-GenImage
Licencia: CC BY-NC-SA 4.0 (solo uso no comercial, citando el origen).
"""
import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

RAIZ = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", default=str(RAIZ / "data" / "raw"))
    args = ap.parse_args()
    ruta = snapshot_download("TheKernel01/Tiny-GenImage", repo_type="dataset",
                             local_dir=args.destino, allow_patterns=["data/*", "README.md"])
    print("Descargado en", ruta)
