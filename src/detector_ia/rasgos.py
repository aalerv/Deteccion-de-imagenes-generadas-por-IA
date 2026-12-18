"""Rasgos fijos (espectro de frecuencia y CLIP) con cache en disco.

Los rasgos se calculan una vez por imagen y perturbacion; despues cada
particion solo ajusta una regresion logistica, que tarda segundos.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .datos import RAIZ, abrir, perturbar, recomprimir_jpeg

CACHE = RAIZ / "cache"


def _clave(rutas: list[str], extra: str) -> str:
    h = hashlib.sha1(extra.encode())
    for r in rutas:
        h.update(r.encode())
    return h.hexdigest()[:16]


def _preparar(ruta: str, perturbacion: str, jpeg_previo: int | None):
    im = abrir(ruta)
    if jpeg_previo:
        im = recomprimir_jpeg(im, jpeg_previo)
    return perturbar(im, perturbacion)


# ---------------------------------------------------------------- frecuencia
def espectro_radial(im, lado: int = 256) -> np.ndarray:
    """Media azimutal del log-espectro de un recorte central en gris.

    Los generadores con capas de sobremuestreo dejan picos y colas anomalas
    en las frecuencias altas; este vector de lado/2 valores las resume.
    """
    g = np.asarray(im.convert("L"), dtype=np.float32)
    h, w = g.shape
    if min(h, w) < lado:  # imagenes pequenas: se rellenan reflejando
        ph, pw = max(0, lado - h), max(0, lado - w)
        g = np.pad(g, ((ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2)), mode="reflect")
        h, w = g.shape
    y0, x0 = (h - lado) // 2, (w - lado) // 2
    g = g[y0:y0 + lado, x0:x0 + lado]
    g = g - g.mean()
    f = np.fft.fftshift(np.abs(np.fft.fft2(g)))
    f = np.log1p(f)
    yy, xx = np.indices(f.shape)
    r = np.hypot(yy - lado / 2, xx - lado / 2).astype(int)
    r = np.minimum(r, lado // 2 - 1)
    suma = np.bincount(r.ravel(), f.ravel(), minlength=lado // 2)
    cuenta = np.bincount(r.ravel(), minlength=lado // 2)
    perfil = suma / np.maximum(cuenta, 1)
    return (perfil - perfil.mean()).astype(np.float32)


def rasgos_frecuencia(df: pd.DataFrame, perturbacion: str, cfg: dict,
                      jpeg_previo: int | None = None) -> np.ndarray:
    lado = cfg["frecuencia"]["lado"]
    clave = _clave(list(df.ruta), f"freq{lado}{perturbacion}{jpeg_previo}")
    archivo = CACHE / "frecuencia" / f"{clave}.npy"
    if archivo.exists():
        return np.load(archivo)
    X = np.stack([espectro_radial(_preparar(r, perturbacion, jpeg_previo), lado)
                  for r in tqdm(df.ruta, desc=f"frecuencia {perturbacion}", leave=False)])
    archivo.parent.mkdir(parents=True, exist_ok=True)
    np.save(archivo, X)
    return X


# ---------------------------------------------------------------------- CLIP
_CLIP = {}


def _modelo_clip(nombre: str, pesos: str, dispositivo: str):
    if (nombre, pesos) not in _CLIP:
        import open_clip
        modelo, _, prep = open_clip.create_model_and_transforms(nombre, pretrained=pesos)
        modelo.eval().to(dispositivo)
        _CLIP[(nombre, pesos)] = (modelo, prep)
    return _CLIP[(nombre, pesos)]


class _Imagenes(torch.utils.data.Dataset):
    def __init__(self, rutas, transform, perturbacion, jpeg_previo):
        self.rutas, self.t, self.p, self.j = list(rutas), transform, perturbacion, jpeg_previo

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        return self.t(_preparar(self.rutas[i], self.p, self.j))


@torch.no_grad()
def rasgos_clip(df: pd.DataFrame, perturbacion: str, cfg: dict,
                jpeg_previo: int | None = None) -> np.ndarray:
    c = cfg["clip"]
    clave = _clave(list(df.ruta), f"clip{c['modelo']}{c['pesos']}{perturbacion}{jpeg_previo}")
    archivo = CACHE / "clip" / f"{clave}.npy"
    if archivo.exists():
        return np.load(archivo)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, prep = _modelo_clip(c["modelo"], c["pesos"], disp)
    carga = torch.utils.data.DataLoader(
        _Imagenes(df.ruta, prep, perturbacion, jpeg_previo), batch_size=c["lote"],
        num_workers=cfg["resnet50"]["trabajadores"])
    salida = []
    for x in tqdm(carga, desc=f"clip {perturbacion}", leave=False):
        with torch.autocast(disp, enabled=disp == "cuda"):
            f = modelo.encode_image(x.to(disp))
        f = torch.nn.functional.normalize(f.float(), dim=-1)
        salida.append(f.cpu().numpy())
    X = np.concatenate(salida).astype(np.float32)
    archivo.parent.mkdir(parents=True, exist_ok=True)
    np.save(archivo, X)
    return X
