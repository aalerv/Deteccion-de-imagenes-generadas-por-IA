"""Prueba con imagenes de la web (24-dic): candidatas reales de Flickr a traves de Openverse.

Solo fotos de Flickr anteriores a 2021: el identificador de foto de Flickr crece con la fecha de subida y
los menores de 50.800.000.000 son de antes de enero de 2021. Pocas peticiones (una cada 15 s).
Anade las filas a pruebas_web/candidatos.csv con fuente "openverse/flickr".

    python scripts/web_openverse.py
"""
import re
import time
from pathlib import Path

import pandas as pd
import requests

RAIZ = Path(__file__).resolve().parents[1]
SAL = RAIZ / "pruebas_web"
UA = {"User-Agent": "DeteccionIA-prueba/1.0 (evaluacion academica de un detector de imagenes)"}
PROHIBIDO = re.compile(r"nud|sex|erot|porn|nsfw|naked|violen|gore|blood|weapon|gun|corpse|lingerie|bikini", re.I)
LIMITE_ID = 50_800_000_000
CONSULTAS = {
    "personas": [("portrait", "photograph"), ("people street", "photograph")],
    "comida": [("food dish", "photograph"), ("breakfast", "photograph")],
    "productos": [("product", "photograph"), ("shoes", "photograph")],
    "paisajes": [("landscape mountains", "photograph"), ("beach", "photograph")],
    "movil": [("iphone photo", "photograph"), ("smartphone snapshot", "photograph")],
    "carteles_capturas": [("poster", "photograph"), ("sign shop", "photograph")],
    "ilustraciones": [("illustration", "illustration"), ("drawing", "illustration")],
}

if __name__ == "__main__":
    filas = []
    for tipo, qs in CONSULTAS.items():
        for q, cat in qs:
            time.sleep(15)
            r = requests.get("https://api.openverse.org/v1/images/", headers=UA, timeout=60,
                             params={"q": q, "category": cat, "source": "flickr", "page_size": 20})
            if r.status_code != 200:
                print(tipo, q, "estado", r.status_code, r.headers.get("retry-after"), flush=True)
                continue
            for x in r.json()["results"]:
                m = re.search(r"/(\d+)_[0-9a-f]+", x["url"])
                if not m or int(m.group(1)) >= LIMITE_ID or PROHIBIDO.search(x.get("title") or ""):
                    continue
                filas.append({"titulo": f"Flickr:{m.group(1)} {x.get('title') or ''}"[:120], "url_original": x["url"],
                              "pagina": x.get("foreign_landing_url"), "mime": "image/jpeg", "ancho": x.get("width") or 0,
                              "alto": x.get("height") or 0, "subida": "antes de 2021 (id Flickr)",
                              "licencia": f"{x.get('license')} {x.get('license_version') or ''}".strip(),
                              "clase": "real", "tipo": tipo, "generador": "", "categoria": f"openverse:{q}",
                              "fuente": "openverse/flickr"})
            print(tipo, q, len(filas), flush=True)
    o = pd.DataFrame(filas).drop_duplicates("url_original")
    c = pd.read_csv(SAL / "candidatos.csv")
    c["fuente"] = c.get("fuente", "commons")
    c["fuente"] = c["fuente"].fillna("commons")
    c = pd.concat([c[c.fuente != "openverse/flickr"], o], ignore_index=True)
    c.to_csv(SAL / "candidatos.csv", index=False)
    print(o.groupby("tipo").size())
