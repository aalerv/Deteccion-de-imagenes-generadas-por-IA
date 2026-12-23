"""Reales variadas (cuarta ronda): fotos, ilustraciones, capturas de pantalla, escaneos y objetos de museo,
todas de antes de los generadores actuales o con autoria humana conocida.

Fuentes y uso:
  - wit:   WIT de Wikipedia (wikimedia/wit_base, CC BY-SA; imagenes de antes de 2021): entrenamiento.
  - rico:  capturas de apps Android (creative-graphic-design/Rico, Rico 2017, CC BY 4.0): entrenamiento.
  - pd12m: PD12M (Spawning, dominio publico / CC0) sin Wikimedia Commons ni el Met: solo validacion.
  - webs:  capturas de paginas web (silatus/1k_Website_Screenshots_and_Metadata, CC BY-NC-SA 4.0): solo validacion.
  - met:   Met Museum Open Access (metmuseum/openaccess, CC0): solo prueba.

Se guardan los bytes originales (sin recomprimir) en data/reales_variadas/<fuente>/ y el indice en
data/reales_variadas/indice.csv. Los parquet se bajan a data/_tmp_hf y se borran al terminar.

    python scripts/descargar_reales_variadas.py
"""
import argparse
import hashlib
import io
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
DESTINO = RAIZ / "data" / "reales_variadas"
TMP = RAIZ / "data" / "_tmp_hf"
HF = "https://huggingface.co/datasets"
EXT = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "GIF": ".gif", "TIFF": ".tif", "BMP": ".bmp", "MPO": ".jpg"}
LADO_MIN, LADO_MAX_PIX = 128, 40_000_000


def guardar(datos: bytes, fuente: str, extra: dict, filas: list) -> bool:
    """Guarda la imagen tal cual si PIL la abre, tiene un tamano razonable y no es animada."""
    try:
        im = Image.open(io.BytesIO(datos))
        fmt, (w, h) = im.format, im.size
        if fmt not in EXT or min(w, h) < LADO_MIN or w * h > LADO_MAX_PIX or getattr(im, "n_frames", 1) > 1:
            return False
        im.convert("RGB").load()
    except Exception:
        return False
    sha = hashlib.sha256(datos).hexdigest()
    ruta = DESTINO / fuente / f"{sha[:16]}{EXT[fmt]}"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)
    filas.append({"ruta": f"{fuente}/{ruta.name}", "fuente": fuente, "sha256": sha, "formato": fmt,
                  "ancho": w, "alto": h, **extra})
    return True


def bajar(url: str, destino: Path) -> Path:
    if not destino.exists():
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            tmp = destino.with_suffix(".part")
            with open(tmp, "wb") as f:
                for trozo in r.iter_content(1 << 20):
                    f.write(trozo)
            tmp.rename(destino)
    return destino


def _bytes(v):
    return v.get("bytes") if isinstance(v, dict) else v


def desde_parquet(p: Path, fuente: str, col: str, n: int, filtro=None, extra=None, cols=()) -> list:
    df = pd.read_parquet(p, columns=[col, *cols])
    if filtro is not None:
        df = df[filtro(df)]
    df = df.sample(frac=1, random_state=0)
    filas = []
    for _, r in df.iterrows():
        if len(filas) >= n:
            break
        b = _bytes(r[col])
        if b:
            guardar(b, fuente, extra(r) if extra else {}, filas)
    print(fuente, len(filas), "de", len(df), flush=True)
    return filas


def pd12m(n: int) -> list:
    meta = pd.read_parquet(TMP / "pd12m_000.parquet")
    lado = meta[["width", "height"]].max(axis=1)
    m = meta[(lado <= 1280) & (lado >= 256) & meta.mime_type.isin(["image/jpeg", "image/png"])
             & ~meta.source.str.contains("Wikimedia|Metropolitan", case=False, na=False)]
    inat = m[m.source == "iNaturalist"].sample(frac=1, random_state=0)
    resto = m[m.source != "iNaturalist"].sample(frac=1, random_state=0)
    cand = pd.concat([inat.head(n // 3 + 200), resto.head(n - n // 3 + 400)])
    filas = []

    def una(r):
        try:
            return r, requests.get(r.url, timeout=60).content
        except Exception:
            return r, None

    with ThreadPoolExecutor(8) as ex:
        for r, b in ex.map(una, [r for _, r in cand.iterrows()]):
            if b and len(filas) < n:
                guardar(b, "pd12m", {"origen": r.source, "licencia": r.license}, filas)
    print("pd12m", len(filas), flush=True)
    return filas


def webs(n: int) -> list:
    filas = []

    def una(i):
        try:
            return requests.get(f"{HF}/silatus/1k_Website_Screenshots_and_Metadata/resolve/main/{i:04d}/screenshot.png",
                                timeout=120).content
        except Exception:
            return None

    with ThreadPoolExecutor(6) as ex:
        for b in ex.map(una, range(1, n + 1)):
            if b:
                guardar(b, "webs", {"origen": "silatus", "licencia": "CC BY-NC-SA 4.0"}, filas)
    print("webs", len(filas), flush=True)
    return filas


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wit", type=int, default=7000)
    ap.add_argument("--rico", type=int, default=3000)
    ap.add_argument("--met", type=int, default=3000)
    ap.add_argument("--pd12m", type=int, default=3000)
    ap.add_argument("--webs", type=int, default=500)
    ap.add_argument("--fuentes", default="wit,rico,met,pd12m,webs")
    args = ap.parse_args()
    TMP.mkdir(parents=True, exist_ok=True)
    indice = DESTINO / "indice.csv"
    previas = pd.read_csv(indice) if indice.exists() else pd.DataFrame()
    hechas = set(previas.fuente) if len(previas) else set()
    filas = []
    for f in args.fuentes.split(","):
        if f in hechas:
            print("ya estaba", f)
            continue
        if f == "wit":
            filas += desde_parquet(bajar(f"{HF}/wikimedia/wit_base/resolve/main/data/train-00000-of-00330.parquet",
                                         TMP / "wit.parquet"), "wit", "image", args.wit,
                                   extra=lambda r: {"origen": "Wikipedia", "licencia": "CC BY-SA"})
        elif f == "rico":
            filas += desde_parquet(bajar(f"{HF}/creative-graphic-design/Rico/resolve/main/ui-screenshots-and-view-hierarchies/train-00013-of-00015.parquet",
                                         TMP / "rico.parquet"), "rico", "screenshot", args.rico,
                                   extra=lambda r: {"origen": "Rico", "licencia": "CC BY 4.0"})
        elif f == "met":
            # dos fragmentos (estan ordenados por departamento): mitad de cada uno
            for frag, local in (("00000", "met.parquet"), ("00030", "met2.parquet")):
                filas += desde_parquet(bajar(f"{HF}/metmuseum/openaccess/resolve/main/default/train/{frag}.parquet",
                                             TMP / local), "met", "jpg", args.met // 2,
                                       filtro=lambda d: d["Is Public Domain"].fillna(False).astype(bool),
                                       extra=lambda r: {"origen": str(r["Department"]), "licencia": "CC0"},
                                       cols=("Is Public Domain", "Department"))
        elif f == "pd12m":
            filas += pd12m(args.pd12m)
        elif f == "webs":
            filas += webs(args.webs)
        pd.concat([previas, pd.DataFrame(filas)], ignore_index=True).to_csv(indice, index=False)
    print(pd.read_csv(indice).fuente.value_counts())
