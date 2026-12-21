"""API REST: recibe imagenes y dice si parecen reales o generadas por IA.

    uvicorn api:app --host 127.0.0.1 --port 8000

Endpoints:
    GET  /                 interfaz web (arrastrar y soltar imagenes)
    GET  /salud            estado y modelo cargado
    POST /detectar         un archivo (campo "archivo")
    POST /detectar/lote    varios archivos (campo "archivos")
"""
from __future__ import annotations

import io
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia.detector import Detector  # noqa: E402

try:  # HEIC/HEIF (fotos de iPhone)
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

MODELO = Path(os.environ.get("DETECTOR_MODELO", RAIZ / "modelos" / "detector.pt"))
MAX_BYTES = 25 * 1024 * 1024
MAX_LOTE = 32
FORMATOS = "JPEG, PNG, WEBP, BMP, GIF, TIFF, HEIC/HEIF y AVIF"
Image.MAX_IMAGE_PIXELS = 80_000_000  # evita bombas de descompresion

estado: dict = {}


@asynccontextmanager
async def ciclo(app: FastAPI):
    estado["detector"] = Detector.cargar(MODELO)
    yield
    estado.clear()


app = FastAPI(title="Detector de imagenes generadas por IA", version="1.0", lifespan=ciclo)
WEB = RAIZ / "src" / "detector_ia" / "web"
app.mount("/static", StaticFiles(directory=WEB), name="static")


def leer_imagen(datos: bytes, nombre: str) -> Image.Image:
    """Abre cualquier formato que entienda Pillow y lo deja en RGB."""
    if len(datos) > MAX_BYTES:
        raise HTTPException(413, f"{nombre}: el archivo supera {MAX_BYTES // (1024 * 1024)} MB.")
    if not datos:
        raise HTTPException(400, f"{nombre}: el archivo esta vacio.")
    try:
        im = Image.open(io.BytesIO(datos))
        im.seek(0)  # GIF y TIFF animados o multipagina: primer fotograma
        im.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(415, f"{nombre}: no se reconoce como imagen. Formatos admitidos: {FORMATOS}.")
    formato, dimensiones = im.format, im.size
    im = ImageOps.exif_transpose(im)
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        im = im.convert("RGBA")
        fondo = Image.new("RGB", im.size, (255, 255, 255))
        fondo.paste(im, mask=im.getchannel("A"))
        rgb = fondo
    else:
        rgb = im.convert("RGB")
    rgb.info["formato"], rgb.info["dimensiones"] = formato, list(dimensiones)
    return rgb


def respuesta(p: float, nombre: str | None = None, im: Image.Image | None = None) -> dict:
    det = estado["detector"]
    # veredicto: "ia", "real" o "dudosa" (franja elegida en validacion donde el detector falla mas);
    # probabilidad_ia esta calibrada en validacion; puntuacion es la salida sin calibrar del ensemble
    r = {"veredicto": det.veredicto(float(p)), "probabilidad_ia": round(float(det.calibrar(p)), 4),
         "puntuacion": round(float(p), 4), "modelo": det.nombre, "umbral": det.umbral,
         "umbral_probabilidad": round(float(det.calibrar(det.umbral)), 4)}
    if det.franja:
        r["franja_dudosa"] = [round(x, 4) for x in det.franja]
    if im is not None and im.info.get("formato"):
        r["formato"], r["dimensiones"] = im.info["formato"], im.info["dimensiones"]
    if nombre is not None:
        r = {"archivo": nombre, **r}
    return r


@app.get("/", include_in_schema=False)
def inicio():
    """Interfaz web: arrastrar imagenes y ver el veredicto. La API documentada esta en /docs."""
    return FileResponse(WEB / "index.html")


@app.get("/salud")
def salud():
    det = estado.get("detector")
    return {"estado": "ok" if det else "sin modelo", "modelo": det.nombre if det else None,
            "dispositivo": det.disp if det else None, "umbral": det.umbral if det else None,
            "umbral_probabilidad": round(float(det.calibrar(det.umbral)), 4) if det else None,
            "franja_dudosa": [round(float(det.calibrar(x)), 4) for x in det.franja] if det and det.franja else None,
            "max_mb": MAX_BYTES // (1024 * 1024), "max_lote": MAX_LOTE}


@app.post("/detectar")
async def detectar(archivo: UploadFile = File(...)):
    im = leer_imagen(await archivo.read(), archivo.filename or "archivo")
    p = estado["detector"].probabilidades([im])[0]
    return respuesta(p, im=im)


@app.post("/detectar/lote")
async def detectar_lote(archivos: list[UploadFile] = File(...)):
    if len(archivos) > MAX_LOTE:
        raise HTTPException(413, f"Como maximo {MAX_LOTE} imagenes por peticion.")
    resultados, imagenes, posiciones = [], [], []
    for a in archivos:
        nombre = a.filename or "archivo"
        try:
            imagenes.append(leer_imagen(await a.read(), nombre))
            posiciones.append(len(resultados))
            resultados.append({"archivo": nombre})
        except HTTPException as e:
            resultados.append({"archivo": nombre, "error": e.detail, "codigo": e.status_code})
    if imagenes:
        probs = estado["detector"].probabilidades(imagenes)
        for p, i in zip(probs, posiciones):
            resultados[i] = respuesta(p, resultados[i]["archivo"], imagenes[posiciones.index(i)])
    return {"resultados": resultados}
