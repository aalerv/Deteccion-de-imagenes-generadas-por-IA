"""Prueba con imagenes de la web (24-dic), fuentes alternativas a Wikimedia Commons (que limita las descargas).

Guarda los bytes tal como los sirve cada fuente, sin recomprimir, en pruebas_web/pool/<fuente>/ con un indice
pruebas_web/pool.csv (fuente, clase, tipo, generador, url, licencia, fecha). El doble de lo necesario por
fuente; la eleccion final (semilla fija, duplicados fuera) la hace scripts/web_prueba.py elegir2.

IA (Hugging Face):
  rapidata     Rapidata, conjuntos de preferencia por modelo (Imagen 4, Seedream 3, Flux 2 Pro, HiDream, Recraft v3)
  nanobanana   bitmind/nano-banana
  gpt          winrisef/gpt-generated-image-collection (copias JPEG del autor: ya procesadas)
  seedream45   ash12321/seedream-4.5-generated-2k (PNG originales)
Reales:
  food101      ethz/food101 (fotos de foodspotting.com, 2014)
  mascotas     timm/oxford-iiit-pet (fotos de la web, 2012)
  coches       tanganke/stanford_cars (fotos de la web, 2013)
  wider        CUHK-CSE/wider_face (fotos de prensa y de la web con personas, 2015)
  nasa         images-api.nasa.gov, hasta 2020 (tamano "medium" de su web)
  loc          Library of Congress, fotos (tamano de su web)
  aic          Art Institute of Chicago, dominio publico (843 px, el de su web)

    python scripts/web_fuentes.py [fuente ...]
"""
import io
import json
import random
import sys
import time
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import requests
from huggingface_hub import HfApi, HfFileSystem
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
POOL = RAIZ / "pruebas_web" / "pool"
UA = {"User-Agent": "DeteccionIA-prueba/1.0 (evaluacion academica de un detector de imagenes)"}
fs = HfFileSystem()
api = HfApi()
N = 50  # candidatas por fuente


def guardar(fuente, clase, datos, filas, **meta):
    im = Image.open(io.BytesIO(datos)); im.load()
    ext = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp", "MPO": ".jpg"}.get(im.format, "." + (im.format or "bin").lower())
    i = sum(1 for f in filas if f["fuente"] == fuente)
    ruta = POOL / fuente / f"{fuente}_{i:03d}{ext}"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_bytes(datos)
    filas.append({"archivo": str(ruta.relative_to(RAIZ / "pruebas_web")).replace("\\", "/"), "fuente": fuente,
                  "clase": clase, "formato": im.format, "ancho": im.size[0], "alto": im.size[1], "bytes": len(datos), **meta})


def parquet_grupo(repo, archivo, columnas, grupo=0):
    f = pq.ParquetFile(fs.open(f"datasets/{repo}/{archivo}", block_size=2**18))
    return f.read_row_group(min(grupo, f.metadata.num_row_groups - 1), columns=columnas).to_pylist()


def _b(v):
    return v.get("bytes") if isinstance(v, dict) else v


def parquets(repo):
    return sorted(s.rfilename for s in api.dataset_info(repo).siblings if s.rfilename.endswith(".parquet"))


def rapidata(filas):
    conj = {"Imagen4_t2i_human_preference": "imagen-4", "Seedream-3_t2i_human_preference": "seedream-3",
            "Flux-2-pro_t2i_human_preference": "flux-2-pro", "Hidream_t2i_human_preference": "hidream",
            "Recraft-v3-24-7-25_t2i_human_preference": "recraft-v3"}
    for nombre, modelo in conj.items():
        repo = f"Rapidata/{nombre}"
        ps = parquets(repo)
        k, vistas = 0, set()
        for archivo in [ps[i * len(ps) // 6] for i in range(6)]:
            for r in parquet_grupo(repo, archivo, ["prompt", "image1", "image2", "model1", "model2"]):
                for j in ("1", "2"):
                    m = str(r[f"model{j}"]).lower()
                    datos = _b(r[f"image{j}"])
                    if (k < N // len(conj) and datos and m.replace("-", "").startswith(modelo.replace("-", "")[:6])
                            and r["prompt"] not in vistas):
                        vistas.add(r["prompt"])  # una imagen por prompt: las comparaciones repiten la misma imagen
                        guardar("rapidata", "ia", datos, filas, tipo="ia", generador=r[f"model{j}"],
                                url=f"https://huggingface.co/datasets/{repo}", licencia="CDLA-Permissive-2.0", fecha="2025")
                        k += 1
        print("rapidata", nombre, k, flush=True)


def nanobanana(filas):
    repo = "bitmind/nano-banana"
    rows = parquet_grupo(repo, parquets(repo)[3], ["image", "format", "uploadtime"])
    for r in rows[:N]:
        guardar("nanobanana", "ia", _b(r["image"]), filas, tipo="ia", generador="nano-banana",
                url=f"https://huggingface.co/datasets/{repo}", licencia="MIT", fecha=str(r.get("uploadtime"))[:10])


def gpt(filas):
    repo = "winrisef/gpt-generated-image-collection"
    z = zipfile.ZipFile(fs.open(f"datasets/{repo}/images/GPT/archives/0001-jpeg.zip", block_size=2**18))
    nombres = [n for n in z.namelist() if n.lower().endswith((".jpg", ".jpeg"))]
    random.Random(0).shuffle(nombres)
    for n in nombres[:N]:
        guardar("gpt", "ia", z.read(n), filas, tipo="ia", generador="gpt-image (ChatGPT)",
                url=f"https://huggingface.co/datasets/{repo}", licencia="MIT", fecha="2025-2026", nota="JPEG del autor")


def seedream45(filas):
    repo = "ash12321/seedream-4.5-generated-2k"
    fsn = sorted(s.rfilename for s in api.dataset_info(repo).siblings if s.rfilename.endswith(".png"))
    random.Random(0).shuffle(fsn)
    for n in fsn[:N]:
        with fs.open(f"datasets/{repo}/{n}", "rb") as f:
            guardar("seedream45", "ia", f.read(), filas, tipo="ia", generador="seedream-4.5",
                    url=f"https://huggingface.co/datasets/{repo}", licencia="sin declarar", fecha="2025-12")


def desde_parquet_real(fuente, repo, archivo, tipo, licencia, fecha, grupos=(0, 1)):
    def f(filas):
        k = 0
        for g in grupos:
            for r in parquet_grupo(repo, archivo, ["image"], g)[:5]:  # 5 por grupo: los grupos van por clase
                if k < N:
                    guardar(fuente, "real", _b(r["image"]), filas, tipo=tipo, generador="",
                            url=f"https://huggingface.co/datasets/{repo}", licencia=licencia, fecha=fecha); k += 1
    return f


def wider(filas):
    z = zipfile.ZipFile(fs.open("datasets/CUHK-CSE/wider_face/data/WIDER_val.zip", block_size=2**18))
    nombres = [n for n in z.namelist() if n.lower().endswith(".jpg")]
    random.Random(0).shuffle(nombres)
    for n in nombres[:N]:
        guardar("wider", "real", z.read(n), filas, tipo="personas", generador="", evento=n.split("/")[-2],
                url="https://huggingface.co/datasets/CUHK-CSE/wider_face", licencia="investigacion no comercial", fecha="2015")


def nasa(filas):
    k = 0
    for q in ["astronaut", "team", "aircraft", "earth", "laboratory"]:
        time.sleep(2)
        j = requests.get("https://images-api.nasa.gov/search", params={"q": q, "media_type": "image", "year_end": 2020},
                         headers=UA, timeout=60).json()
        for it in j["collection"]["items"][:N // 5]:
            time.sleep(1)
            hrefs = requests.get(it["href"], headers=UA, timeout=60).json()
            med = [h for h in hrefs if h.endswith("~medium.jpg")] or [h for h in hrefs if h.endswith("~orig.jpg")]
            if not med:
                continue
            r = requests.get(med[0].replace("http://", "https://"), headers=UA, timeout=60)
            if r.ok:
                d = it["data"][0]
                guardar("nasa", "real", r.content, filas, tipo="nasa", generador="", url=med[0],
                        licencia="NASA, dominio publico", fecha=d.get("date_created", "")[:10]); k += 1
    print("nasa", k)


def loc(filas):
    k = 0
    for q in ["street", "store", "family", "market"]:
        time.sleep(3)
        j = requests.get("https://www.loc.gov/photos/", params={"q": q, "fo": "json", "c": 25}, headers=UA, timeout=60).json()
        for it in j.get("results", []):
            urls = [u for u in it.get("image_url", []) if ".jpg" in u]
            if k >= N or not urls:
                continue
            u = urls[min(2, len(urls) - 1)].split("#")[0]
            time.sleep(2)
            r = requests.get(u, headers=UA, timeout=60)
            if r.ok and r.headers.get("content-type", "").startswith("image"):
                guardar("loc", "real", r.content, filas, tipo="archivo", generador="", url=u,
                        licencia="; ".join(it.get("rights", []) if isinstance(it.get("rights"), list) else [str(it.get("rights", ""))])[:80],
                        fecha=str(it.get("date", ""))[:10]); k += 1
    print("loc", k)


def aic(filas):
    k = 0
    for q in ["portrait", "street", "still life", "landscape", "illustration"]:
        time.sleep(2)
        j = requests.get("https://api.artic.edu/api/v1/artworks/search", headers=UA, timeout=60,
                         params={"q": q, "query[term][is_public_domain]": "true", "limit": 15,
                                 "fields": "id,title,image_id,date_display"}).json()
        for it in j.get("data", []):
            if k >= N or not it.get("image_id"):
                continue
            u = f"https://www.artic.edu/iiif/2/{it['image_id']}/full/843,/0/default.jpg"
            time.sleep(2)
            r = requests.get(u, headers=UA, timeout=60)
            if r.ok:
                guardar("aic", "real", r.content, filas, tipo="ilustraciones", generador="", url=u,
                        licencia="CC0 (dominio publico)", fecha=str(it.get("date_display"))[:20]); k += 1
    print("aic", k)


FUENTES = {"rapidata": rapidata, "nanobanana": nanobanana, "gpt": gpt, "seedream45": seedream45,
           "food101": desde_parquet_real("food101", "ethz/food101", "data/validation-00000-of-00003.parquet", "comida",
                                         "investigacion (foodspotting)", "2014", tuple(range(0, 30, 3))),
           "mascotas": desde_parquet_real("mascotas", "timm/oxford-iiit-pet", "data/test-00000-of-00001.parquet", "animales",
                                          "CC BY-SA 4.0", "2012", tuple(range(0, 37, 3))),
           "coches": desde_parquet_real("coches", "tanganke/stanford_cars", "data/test-00000-of-00002.parquet", "productos",
                                        "investigacion no comercial", "2013", tuple(range(0, 40, 4))),
           "wider": wider, "nasa": nasa, "loc": loc, "aic": aic}

if __name__ == "__main__":
    idx = RAIZ / "pruebas_web" / "pool.csv"
    viejas = pd.read_csv(idx) if idx.exists() else pd.DataFrame(columns=["fuente"])
    for nombre in (sys.argv[1:] or list(FUENTES)):
        filas = []
        try:
            FUENTES[nombre](filas)
        except Exception as e:
            print(nombre, "FALLO", repr(e)[:300], flush=True)
        viejas = pd.concat([viejas[viejas.fuente != nombre], pd.DataFrame(filas)], ignore_index=True)
        viejas.to_csv(idx, index=False)
        print(nombre, len(filas), flush=True)
