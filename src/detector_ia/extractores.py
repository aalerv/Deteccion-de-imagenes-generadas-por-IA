"""Rasgos de redes preentrenadas congeladas, por capa, con cache en disco.

Para cada imagen se guarda, en cada bloque del transformer, el token de clase
(o la media si el modelo no tiene) y la media de los tokens de parche. Las capas
intermedias de CLIP conservan mas detalle de bajo nivel que la ultima y suelen
generalizar mejor a generadores nuevos, asi que se guardan todas y la busqueda
elige cuales usar. Tambien se guarda el embedding final del modelo.

Formato en disco (cache/rasgos/<extractor>/<clave>_capas.npy): float16 con forma
(n_imagenes, n_capas, 2, dim); y <clave>_final.npy con forma (n_imagenes, dim_final).
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from .datos import RAIZ, abrir, perturbar, recomprimir_jpeg

CACHE = RAIZ / "cache" / "rasgos"


@dataclass(frozen=True)
class Extractor:
    """Una red congelada y su preprocesado.

    fuente: "open_clip" o "timm".
    prep: "nativo" usa el preprocesado del modelo (redimensiona y recorta);
          "recorte" solo recorta el centro sin reducir, para no borrar las
          huellas de alta frecuencia (las imagenes pequenas se amplian).
    paso_capas: guarda una de cada n capas (para modelos muy grandes).
    """
    nombre: str
    fuente: str
    modelo: str
    pesos: str = ""
    prep: str = "nativo"
    paso_capas: int = 1
    lote: int = 64
    extra: dict = field(default_factory=dict, hash=False, compare=False)


# Catalogo de extractores probados. El nombre es el que aparece en los resultados.
CATALOGO = {e.nombre: e for e in [
    Extractor("clip_L14", "open_clip", "ViT-L-14", "openai"),
    Extractor("clip_L14_recorte", "open_clip", "ViT-L-14", "openai", prep="recorte"),
    Extractor("clip_L14_336", "open_clip", "ViT-L-14-336", "openai", lote=32),
    Extractor("clip_H14_laion", "open_clip", "ViT-H-14", "laion2b_s32b_b79k", lote=32),
    Extractor("clip_bigG_laion", "open_clip", "ViT-bigG-14", "laion2b_s39b_b160k", paso_capas=2, lote=16),
    Extractor("clip_L14_dfn", "open_clip", "ViT-L-14-quickgelu", "dfn2b"),
    Extractor("eva02_L14", "open_clip", "EVA02-L-14", "merged2b_s4b_b131k"),
    Extractor("siglip_so400m", "open_clip", "ViT-SO400M-14-SigLIP-384", "webli", lote=16),
    Extractor("siglip2_so400m", "open_clip", "ViT-SO400M-14-SigLIP2-378", "webli", lote=16),
    Extractor("dinov2_L14", "timm", "vit_large_patch14_dinov2.lvd142m", extra={"img_size": 224}),
    Extractor("dinov2_L14_reg", "timm", "vit_large_patch14_reg4_dinov2.lvd142m", extra={"img_size": 224}),
    Extractor("dinov2_g14", "timm", "vit_giant_patch14_dinov2.lvd142m", paso_capas=2, lote=16,
              extra={"img_size": 224}),
    Extractor("convnext_xxl_clip", "open_clip", "convnext_xxlarge", "laion2b_s34b_b82k_augreg_soup", lote=16),
]}


class MinLadoRecorte:
    """Amplia si algun lado es menor que `lado` y recorta el centro sin reducir."""
    def __init__(self, lado: int):
        self.lado = lado

    def __call__(self, im):
        w, h = im.size
        if min(w, h) < self.lado:
            s = self.lado / min(w, h)
            im = im.resize((max(self.lado, round(w * s)), max(self.lado, round(h * s))), Image.BICUBIC)
        return transforms.functional.center_crop(im, self.lado)


def _normalizacion(prep) -> tuple[list[float], list[float], int]:
    media, desv, lado = None, None, None
    for t in getattr(prep, "transforms", []):
        if isinstance(t, transforms.Normalize):
            media, desv = list(t.mean), list(t.std)
        if isinstance(t, (transforms.CenterCrop,)):
            s = t.size
            lado = s[0] if isinstance(s, (tuple, list)) else s
    return media, desv, lado


class _Red:
    """Carga la red y devuelve (capas, final) para un lote."""

    def __init__(self, ex: Extractor, disp: str):
        self.ex, self.disp = ex, disp
        self.capturas = []
        if ex.fuente == "open_clip":
            import open_clip
            modelo, _, prep = open_clip.create_model_and_transforms(ex.modelo, pretrained=ex.pesos)
            self.modelo = modelo.visual.eval().to(disp).half()
            v = self.modelo
            if hasattr(v, "transformer"):
                self.bloques = list(v.transformer.resblocks)
                self.prefijo = 1
                self.batch_first = getattr(v.transformer, "batch_first", True)
            elif hasattr(v, "trunk") and hasattr(v.trunk, "blocks"):
                self.bloques = list(v.trunk.blocks)
                self.prefijo = getattr(v.trunk, "num_prefix_tokens", 0)
                self.batch_first = True
            else:  # ConvNeXt: solo embedding final
                self.bloques, self.prefijo, self.batch_first = [], 0, True
            self.final = lambda x: self.modelo(x)
        else:
            import timm
            modelo = timm.create_model(ex.modelo, pretrained=True, num_classes=0, **ex.extra)
            self.modelo = modelo.eval().to(disp).half()
            cfg = timm.data.resolve_data_config(model=modelo)
            if "img_size" in ex.extra:
                cfg["input_size"] = (3, ex.extra["img_size"], ex.extra["img_size"])
            prep = timm.data.create_transform(**cfg)
            self.bloques = list(modelo.blocks)
            self.prefijo = getattr(modelo, "num_prefix_tokens", 1)
            self.batch_first = True
            self.final = lambda x: self.modelo(x)
        self.bloques = self.bloques[ex.paso_capas - 1::ex.paso_capas] if self.bloques else []
        media, desv, lado = _normalizacion(prep)
        self.lado = lado
        if ex.prep == "nativo":
            self.transform = prep
        else:
            self.transform = transforms.Compose([MinLadoRecorte(lado), transforms.ToTensor(),
                                                 transforms.Normalize(media, desv)])
        for b in self.bloques:
            b.register_forward_hook(self._gancho)

    def _gancho(self, modulo, entrada, salida):
        if isinstance(salida, tuple):
            salida = salida[0]
        if not self.batch_first:
            salida = salida.transpose(0, 1)
        if self.prefijo > 0:
            cls = salida[:, 0]
        else:
            cls = salida.mean(1)
        parches = salida[:, self.prefijo:].mean(1)
        self.capturas.append(torch.stack([cls, parches], 1).float())

    @torch.no_grad()
    def __call__(self, x):
        self.capturas = []
        f = self.final(x.to(self.disp).half()).float()
        f = torch.nn.functional.normalize(f, dim=-1)
        capas = torch.stack(self.capturas, 1) if self.capturas else None
        return capas, f


class _Imagenes(torch.utils.data.Dataset):
    def __init__(self, rutas, transform, perturbacion, jpeg_previo):
        self.rutas, self.t, self.p, self.j = list(rutas), transform, perturbacion, jpeg_previo

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        im = aplicar_jpeg(abrir(self.rutas[i]), self.rutas[i], self.j)
        return self.t(perturbar(im, self.p))


def aplicar_jpeg(im, ruta: str, j) -> Image.Image:
    """Recompresion previa. j puede ser:
      - una calidad: todas las imagenes se recomprimen con ella;
      - "fA+B": las falsas se comprimen antes con calidad A y luego todas con B,
        de modo que reales y falsas llegan con doble compresion JPEG;
      - "frA-B+C": igual, pero la primera calidad de cada falsa se elige entre
        A y B (fija por imagen, a partir de su ruta), para que no haya una
        firma de calidad unica que delate a las falsas."""
    if not j:
        return im
    if isinstance(j, str) and j.startswith("f"):
        primera, b = j[1:].split("+")
        if primera.startswith("r"):
            lo, hi = map(int, primera[1:].split("-"))
            h = int(hashlib.md5(Path(ruta).name.encode() + Path(ruta).parent.name.encode()).hexdigest(), 16)
            a = lo + h % (hi - lo + 1)
        else:
            a = int(primera)
        if "Real" not in Path(ruta).parts:
            im = recomprimir_jpeg(im, a)
        return recomprimir_jpeg(im, int(b))
    return recomprimir_jpeg(im, int(j))


def _clave(rutas, extra: str) -> str:
    h = hashlib.sha1(extra.encode())
    for r in rutas:
        h.update(r.encode())
    return h.hexdigest()[:16]


_REDES: dict = {}


def rasgos(df: pd.DataFrame, ex: Extractor | str, perturbacion: str = "original",
           jpeg_previo: int | str | None = None, trabajadores: int = 8):
    """Devuelve (capas, final) como arrays en memoria mapeada.

    capas tiene forma (n, n_capas, 2, dim) o es None para redes sin bloques.
    """
    if isinstance(ex, str):
        ex = CATALOGO[ex]
    clave = _clave(list(df.ruta), f"{ex.modelo}|{ex.pesos}|{ex.prep}|{ex.paso_capas}|{perturbacion}|{jpeg_previo}")
    carpeta = CACHE / ex.nombre
    f_capas, f_final = carpeta / f"{clave}_capas.npy", carpeta / f"{clave}_final.npy"
    if f_final.exists():
        capas = np.load(f_capas, mmap_mode="r") if f_capas.exists() else None
        return capas, np.load(f_final, mmap_mode="r")
    carpeta.mkdir(parents=True, exist_ok=True)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    if ex.nombre not in _REDES:
        _REDES.clear()
        torch.cuda.empty_cache()
        _REDES[ex.nombre] = _Red(ex, disp)
    red = _REDES[ex.nombre]
    carga = torch.utils.data.DataLoader(_Imagenes(df.ruta, red.transform, perturbacion, jpeg_previo),
                                        batch_size=ex.lote, num_workers=trabajadores,
                                        persistent_workers=False)
    n = len(df)
    m_capas = m_final = None
    i = 0
    tmp_c, tmp_f = f_capas.with_suffix(".tmp.npy"), f_final.with_suffix(".tmp.npy")
    for x in tqdm(carga, desc=f"{ex.nombre} {perturbacion}{' j' + str(jpeg_previo) if jpeg_previo else ''}",
                  leave=False, mininterval=30):
        capas, final = red(x)
        if m_final is None:
            m_final = np.lib.format.open_memmap(tmp_f, mode="w+", dtype=np.float32,
                                                shape=(n, final.shape[1]))
            if capas is not None:
                m_capas = np.lib.format.open_memmap(tmp_c, mode="w+", dtype=np.float16,
                                                    shape=(n, *capas.shape[1:]))
        b = len(x)
        m_final[i:i + b] = final.cpu().numpy()
        if m_capas is not None:
            m_capas[i:i + b] = capas.cpu().numpy().astype(np.float16)
        i += b
    m_final.flush()
    del m_final
    os.replace(tmp_f, f_final)
    if m_capas is not None:
        m_capas.flush()
        del m_capas
        os.replace(tmp_c, f_capas)
    return rasgos(df, ex, perturbacion, jpeg_previo, trabajadores)


def liberar():
    _REDES.clear()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def seleccionar(capas, final, sel: str) -> np.ndarray:
    """Convierte una seleccion ("final", "c12", "p12", "cp12", "c8-16", "c8-16m") en matriz."""
    if sel == "final":
        return np.asarray(final, dtype=np.float32)
    m = re.fullmatch(r"(cp|c|p)(\d+)(?:-(\d+))?(m?)", sel)
    if not m:
        raise ValueError(f"Seleccion de capas no valida: {sel}")
    tok = {"c": [0], "p": [1], "cp": [0, 1]}[m.group(1)]
    a = int(m.group(2))
    ls = list(range(a, int(m.group(3)) + 1)) if m.group(3) else [a]
    bloque = np.asarray(capas[:, ls][:, :, tok], dtype=np.float32)  # n, L, T, d
    if m.group(4) == "m":
        bloque = bloque.mean(1, keepdims=True)
    return bloque.reshape(len(bloque), -1)
