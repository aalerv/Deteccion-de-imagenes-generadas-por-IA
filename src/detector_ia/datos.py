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
    if nombre == "desenfoque":
        from PIL import ImageFilter
        return im.filter(ImageFilter.GaussianBlur(1))
    raise ValueError(f"Perturbacion desconocida: {nombre}")
