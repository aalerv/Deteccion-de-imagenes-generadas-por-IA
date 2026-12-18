"""Detector de video: fotogramas con ffmpeg, puntuacion por fotograma y agregacion por video.

Reutiliza el detector de imagenes (modelos/detector.pt) sin cambiarlo: cada
fotograma se puntua como una imagen y la probabilidad del video sale de
agregar las de sus fotogramas.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))

N_FOTOGRAMAS = 8
# Agregacion principal, fijada antes de ver ningun resultado: media de las
# probabilidades de los fotogramas con el umbral del detector de imagenes.
AGREGACION = "media"


def _buscar(nombre: str) -> str:
    """ffmpeg/ffprobe: variable FFMPEG_DIR, luego PATH, luego imageio-ffmpeg."""
    carpeta = os.environ.get("FFMPEG_DIR")
    if carpeta and (Path(carpeta) / f"{nombre}.exe").exists():
        return str(Path(carpeta) / f"{nombre}.exe")
    if carpeta and (Path(carpeta) / nombre).exists():
        return str(Path(carpeta) / nombre)
    ruta = shutil.which(nombre)
    if ruta:
        return ruta
    if nombre == "ffmpeg":
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            pass
    raise FileNotFoundError(f"No encuentro {nombre}. Instala ffmpeg o define FFMPEG_DIR con su carpeta bin.")


def info(ruta: str | Path) -> dict:
    """Duracion, resolucion, fps y codec del primer flujo de video."""
    try:
        ffprobe = _buscar("ffprobe")
    except FileNotFoundError:
        ffprobe = None
    if ffprobe:
        r = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height,codec_name,avg_frame_rate,nb_frames:format=duration",
                            "-of", "json", str(ruta)], capture_output=True, text=True, check=True)
        d = json.loads(r.stdout)
        s, f = d["streams"][0], d.get("format", {})
        num, den = (s.get("avg_frame_rate") or "0/1").split("/")
        return {"ancho": int(s["width"]), "alto": int(s["height"]), "codec": s.get("codec_name"),
                "fps": float(num) / float(den) if float(den) else 0.0,
                "duracion": float(f.get("duration") or 0.0)}
    # sin ffprobe: solo la duracion, leyendo la cabecera que imprime ffmpeg
    r = subprocess.run([_buscar("ffmpeg"), "-i", str(ruta)], capture_output=True, text=True)
    import re
    m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", r.stderr)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    return {"ancho": None, "alto": None, "codec": None, "fps": None, "duracion": dur}


def fotogramas(ruta: str | Path, n: int = N_FOTOGRAMAS) -> list[Image.Image]:
    """n fotogramas repartidos uniformemente (centro de n tramos iguales), en PNG sin perdidas."""
    dur = info(ruta)["duracion"]
    ffmpeg = _buscar("ffmpeg")
    ims = []
    tiempos = [dur * (i + 0.5) / n for i in range(n)] if dur > 0 else [0.0]
    for t in tiempos:
        r = subprocess.run([ffmpeg, "-v", "error", "-ss", f"{t:.3f}", "-i", str(ruta), "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True)
        if r.returncode == 0 and r.stdout:
            ims.append(Image.open(io.BytesIO(r.stdout)).convert("RGB"))
    if not ims:  # seek fallido (duracion mal declarada): primer fotograma
        r = subprocess.run([ffmpeg, "-v", "error", "-i", str(ruta), "-frames:v", "1",
                            "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True, check=True)
        ims.append(Image.open(io.BytesIO(r.stdout)).convert("RGB"))
    return ims


def igualar(ruta: str | Path, destino: str | Path, lado: int = 512, crf: int = 23) -> Path:
    """Recorte cuadrado central, escala a lado x lado y recodifica en H.264 (CRF fijo).

    Deja reales y falsas con la misma resolucion, el mismo codec y la misma
    compresion, para medir el detector sin el atajo de formato o tamano.
    """
    destino = Path(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    vf = f"crop='min(iw,ih)':'min(iw,ih)',scale={lado}:{lado}:flags=bicubic,format=yuv420p"
    subprocess.run([_buscar("ffmpeg"), "-v", "error", "-y", "-i", str(ruta), "-an", "-vf", vf,
                    "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), str(destino)], check=True)
    return destino


def agregar(probs: np.ndarray, umbral: float) -> dict:
    """Varias agregaciones de las probabilidades de los fotogramas de un video."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)).mean()
    return {"media": float(p.mean()), "mediana": float(np.median(p)),
            "media_logit": float(1 / (1 + np.exp(-logit))), "maximo": float(p.max()),
            "voto": float(np.mean(p >= umbral))}


SONDA = RAIZ / "modelos" / "sonda_video.joblib"


def rasgos_video(det, ims: list[Image.Image]) -> dict:
    """Rasgos congelados de cada miembro del detector, promediados sobre los fotogramas."""
    import torch
    from detector_ia import extractores
    sal = {}
    with torch.no_grad():
        for ext, red in det.redes.items():
            capas, final = red(torch.stack([red.transform(im) for im in ims]))
            sal[ext] = (None if capas is None else capas.cpu().numpy(), final.cpu().numpy())
    out = {}
    for r, _ in det.miembros:
        ext, s = r.split(":")
        out[r] = extractores.seleccionar(*sal[ext], s).mean(0).astype(np.float32)
    return out


class DetectorVideo:
    """modo "sonda" (por defecto si existe modelos/sonda_video.joblib): sonda entrenada con video,
    sobre el video igualado. modo "imagen": el detector de imagenes tal cual, media de fotogramas."""

    def __init__(self, modelo: str | Path = RAIZ / "modelos" / "detector.pt", modo: str | None = None):
        from detector_ia.detector import Detector
        self.det = Detector.cargar(modelo)
        self.umbral = self.det.umbral
        self.modo = modo or ("sonda" if SONDA.exists() else "imagen")
        if self.modo == "sonda":
            import joblib
            self.sonda = joblib.load(SONDA)

    def detectar_sonda(self, ruta: str | Path, n: int = N_FOTOGRAMAS) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            ims = fotogramas(igualar(ruta, Path(tmp) / "v.mp4"), n)
        X = rasgos_video(self.det, ims)
        p = float(np.mean([m.predict_proba(X[r][None])[0, 1] for r, m in self.sonda["sondas"].items()]))
        u = self.sonda["umbral"]
        return {"veredicto": "ia" if p >= u else "real", "probabilidad_ia": round(p, 4), "umbral": u,
                "modo": "sonda de video"}

    def puntuar_fotogramas(self, ims: list[Image.Image], lote: int = 16) -> np.ndarray:
        return np.concatenate([self.det.probabilidades(ims[i:i + lote]) for i in range(0, len(ims), lote)])

    def detectar(self, ruta: str | Path, n: int = N_FOTOGRAMAS, igualado: bool = False) -> dict:
        if self.modo == "sonda":
            return self.detectar_sonda(ruta, n)
        if igualado:
            with tempfile.TemporaryDirectory() as tmp:
                return self.detectar(igualar(ruta, Path(tmp) / "v.mp4"), n)
        probs = self.puntuar_fotogramas(fotogramas(ruta, n))
        ag = agregar(probs, self.umbral)
        p = ag[AGREGACION]
        return {"veredicto": "ia" if p >= self.umbral else "real", "probabilidad_ia": round(p, 4),
                "umbral": self.umbral, "modo": "detector de imagenes", "fotogramas": [round(float(x), 4) for x in probs],
                "agregaciones": {k: round(v, 4) for k, v in ag.items()}}
