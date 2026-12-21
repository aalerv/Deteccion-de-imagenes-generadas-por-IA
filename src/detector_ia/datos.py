"""Indice de imagenes, particiones por generador y perturbaciones de prueba."""
from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from PIL import Image

RAIZ = Path(__file__).resolve().parents[2]
REAL = "Real"


def cargar_config(ruta: str | Path = RAIZ / "configs" / "base.yaml") -> dict:
    with open(ruta, encoding="utf-8") as f:
        return yaml.safe_load(f)


def cargar_indice(ruta: str | Path) -> pd.DataFrame:
    """Lee el CSV con columnas ruta, particion (train/test), generador y etiqueta."""
    ruta = Path(ruta)
    if not ruta.is_absolute():
        ruta = RAIZ / ruta
    df = pd.read_csv(ruta)
    df["ruta"] = df["ruta"].map(lambda r: str(ruta.parent / r))
    return df


@dataclass
class Particion:
    nombre: str                 # p. ej. "solo_SD15" o "sin_Midjourney"
    entrenamiento: pd.DataFrame
    prueba: pd.DataFrame
    generadores_vistos: list[str]


def particiones(indice: pd.DataFrame, protocolo: str, generadores: list[str],
                semilla: int = 0) -> list[Particion]:
    """Devuelve las particiones de un protocolo.

    sd15: version del protocolo de referencia de GenImage, que entrena solo
          con Stable Diffusion 1.4. Tiny-GenImage no lo incluye, asi que se
          entrena solo con Stable Diffusion 1.5, su continuacion directa, y se
          evalua con todos los generadores.
    logo: dejar un generador fuera. Se entrena con todos menos uno y se
          evalua con todos, de modo que el excluido es el no visto.

    Las imagenes reales de entrenamiento salen siempre de la particion train
    y las de prueba de la particion test, asi que ninguna imagen se repite.

    Entrenamiento y prueba van 1:1. En entrenamiento se submuestrean las
    reales (sin reemplazo, con la semilla dada) hasta igualar el numero de
    falsas; si hay menos reales que falsas se usan todas. En prueba el
    emparejamiento 1:1 se hace por generador en metricas.por_generador.
    """
    train = indice[indice.particion == "train"]
    test = indice[indice.particion == "test"]
    if protocolo == "sd15":
        grupos = [("solo_SD15", ["SD15"])]
    elif protocolo == "logo":
        grupos = [(f"sin_{g}", [x for x in generadores if x != g]) for g in generadores]
    else:
        raise ValueError(f"Protocolo desconocido: {protocolo}")
    salida = []
    for nombre, vistos in grupos:
        falsas = train[train.generador.isin(vistos)]
        reales = train[train.generador == REAL]
        if len(reales) > len(falsas):
            reales = reales.sample(n=len(falsas), replace=False, random_state=semilla)
        ent = pd.concat([reales, falsas]).sort_index().reset_index(drop=True)
        salida.append(Particion(nombre, ent, test.reset_index(drop=True), vistos))
    return salida


def abrir(ruta: str) -> Image.Image:
    with Image.open(ruta) as im:
        return im.convert("RGB")


def recomprimir_jpeg(im: Image.Image, calidad: int) -> Image.Image:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=calidad)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def recomprimir(im: Image.Image, formato: str, calidad: int) -> Image.Image:
    """Guarda y vuelve a abrir la imagen con compresion con perdida (JPEG, WEBP, AVIF o HEIF)."""
    if formato == "JPEG":
        return recomprimir_jpeg(im, calidad)
    if formato == "HEIF":
        from pillow_heif import register_heif_opener
        register_heif_opener()
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=formato, quality=calidad)
    buf.seek(0)
    with Image.open(buf) as out:
        return out.convert("RGB")


def perturbar(im: Image.Image, nombre: str) -> Image.Image:
    """Aplica una de las perturbaciones de robustez a una imagen.

    original, jpegQ, webpQ, avifQ, heicQ (recompresion con calidad Q), mitad y
    cuarto (reduccion), recorte (60 % central, sin reescalar) y desenfoque
    (gaussiano de radio 1).
    """
    if nombre == "original":
        return im
    for prefijo, formato in (("jpeg", "JPEG"), ("webp", "WEBP"), ("avif", "AVIF"), ("heic", "HEIF")):
        if nombre.startswith(prefijo):
            return recomprimir(im, formato, int(nombre[len(prefijo):]))
    if nombre in ("mitad", "cuarto"):
        f = 2 if nombre == "mitad" else 4
        w, h = im.size
        return im.resize((max(1, w // f), max(1, h // f)), Image.BICUBIC)
    if nombre == "recorte":
        w, h = im.size
        cw, ch = round(w * 0.6), round(h * 0.6)
        x, y = (w - cw) // 2, (h - ch) // 2
        return im.crop((x, y, x + cw, y + ch))
    if nombre.startswith("web"):
        return cadena_web(im, int(nombre[3:] or 0))
    if nombre == "desenfoque":
        from PIL import ImageFilter
        return im.filter(ImageFilter.GaussianBlur(1))
    raise ValueError(f"Perturbacion desconocida: {nombre}")


def cadena_web(im: Image.Image, variante: int = 0) -> Image.Image:
    """Simula el camino de una imagen descargada de la web (buscadores, redes, capturas).

    La cadena es aleatoria pero fija para cada imagen y variante (la semilla sale
    del contenido de la imagen), y se aplica igual a reales y falsas:
      - a veces un recorte (60-100 % del area) o bordes de captura de pantalla;
      - reescalado a un lado menor entre 150 y 1024 px (log-uniforme; 1 de cada 4,
        miniatura de 200-500 px) con un filtro al azar;
      - compresion JPEG (calidad 50-95), WEBP (50-95) o PNG, y a veces una segunda.
    """
    import zlib
    import numpy as np
    from PIL import ImageOps
    semilla = zlib.crc32(im.resize((8, 8)).tobytes()) + 7919 * variante
    r = np.random.default_rng(semilla)
    im = im.convert("RGB")
    w, h = im.size
    if r.random() < 0.25:
        f = np.sqrt(r.uniform(0.6, 1.0))
        cw, ch = max(16, round(w * f)), max(16, round(h * f))
        x, y = int(r.integers(0, w - cw + 1)), int(r.integers(0, h - ch + 1))
        im = im.crop((x, y, x + cw, y + ch))
    filtros = [Image.BILINEAR, Image.BICUBIC, Image.LANCZOS, Image.BOX, Image.HAMMING]
    lado = r.uniform(200, 500) if r.random() < 0.25 else float(np.exp(r.uniform(np.log(150), np.log(1024))))
    w, h = im.size
    s = lado / min(w, h)
    im = im.resize((max(8, round(w * s)), max(8, round(h * s))), filtros[int(r.integers(len(filtros)))])
    if r.random() < 0.1:
        borde = int(r.integers(4, 40))
        color = tuple(int(c) for c in r.integers(0, 256, 3)) if r.random() < 0.5 else (255, 255, 255)
        im = ImageOps.expand(im, border=borde, fill=color)
    for _ in range(2 if r.random() < 0.3 else 1):
        u = r.random()
        if u < 0.7:
            im = recomprimir(im, "JPEG", int(r.integers(50, 96)))
        elif u < 0.9:
            im = recomprimir(im, "WEBP", int(r.integers(50, 96)))
    return im
