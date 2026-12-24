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
import io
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
CACHE_SEL = RAIZ / "cache" / "seleccion"  # solo las capas que usan los modelos (float16), mucho mas pequena


@dataclass(frozen=True)
class Extractor:
    """Una red congelada y su preprocesado.

    fuente: "open_clip" o "timm".
    prep: "nativo" usa el preprocesado del modelo (redimensiona y recorta);
          "recorte" solo recorta el centro sin reducir, para no borrar las
          huellas de alta frecuencia (las imagenes pequenas se amplian);
          "recorte5": cinco recortes sin reducir (centro y esquinas) y la media
          de sus rasgos, para ver mas superficie de las imagenes grandes.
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
    # Los pesos de OpenAI se entrenaron con QuickGELU; sin forzarlo, open_clip usa GELU
    # y las activaciones intermedias se desvian un poco de las originales.
    Extractor("clip_L14q", "open_clip", "ViT-L-14", "openai", extra={"force_quick_gelu": True}),
    Extractor("clip_L14q_recorte", "open_clip", "ViT-L-14", "openai", prep="recorte",
              extra={"force_quick_gelu": True}),
    Extractor("clip_L14q_336", "open_clip", "ViT-L-14-336", "openai", lote=32, extra={"force_quick_gelu": True}),
    Extractor("clip_L14q_336_recorte", "open_clip", "ViT-L-14-336", "openai", prep="recorte", lote=32,
              extra={"force_quick_gelu": True}),
    Extractor("clip_L14_recorte5", "open_clip", "ViT-L-14", "openai", prep="recorte5", lote=16),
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
    """Amplia si algun lado es menor que `lado` y recorta el centro sin reducir
    (o los cinco recortes de FiveCrop si cinco=True)."""
    def __init__(self, lado: int, cinco: bool = False):
        self.lado, self.cinco = lado, cinco

    def __call__(self, im):
        w, h = im.size
        if min(w, h) < self.lado:
            s = self.lado / min(w, h)
            im = im.resize((max(self.lado, round(w * s)), max(self.lado, round(h * s))), Image.BICUBIC)
        if self.cinco:
            return transforms.functional.five_crop(im, self.lado)
        return transforms.functional.center_crop(im, self.lado)


class _Apilar:
    """Normaliza cada recorte y los apila en un tensor (recortes, 3, alto, ancho)."""
    def __init__(self, media, desv):
        self.norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(media, desv)])

    def __call__(self, recortes):
        return torch.stack([self.norm(r) for r in recortes])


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
        # fp16 en GPU; en CPU fp16 es muchisimo mas lento, asi que float32
        self.tipo = torch.float16 if str(disp).startswith("cuda") else torch.float32
        self.capturas = []
        if ex.fuente == "open_clip":
            import open_clip
            modelo, _, prep = open_clip.create_model_and_transforms(ex.modelo, pretrained=ex.pesos, **ex.extra)
            self.modelo = modelo.visual.eval().to(disp).to(self.tipo)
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
            self.modelo = modelo.eval().to(disp).to(self.tipo)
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
        elif ex.prep == "recorte5":
            self.transform = transforms.Compose([MinLadoRecorte(lado, cinco=True), _Apilar(media, desv)])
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
        k = 1
        if x.dim() == 5:  # varios recortes por imagen: se promedian sus rasgos
            k = x.shape[1]
            x = x.flatten(0, 1)
        self.capturas = []
        f = self.final(x.to(self.disp, self.tipo)).float()
        f = torch.nn.functional.normalize(f, dim=-1)
        capas = torch.stack(self.capturas, 1) if self.capturas else None
        if k > 1:
            f = f.unflatten(0, (-1, k)).mean(1)
            capas = None if capas is None else capas.unflatten(0, (-1, k)).mean(1)
        return capas, f


class _Imagenes(torch.utils.data.Dataset):
    def __init__(self, rutas, transform, perturbacion, jpeg_previo):
        self.rutas, self.t, self.p, self.j = list(rutas), transform, perturbacion, jpeg_previo

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        im = aplicar_jpeg(abrir(self.rutas[i]), self.rutas[i], self.j)
        return self.t(perturbar(im, self.p))


# Calidad JPEG estimada (por la tabla de cuantizacion) de 3.000 reales de train de
# Tiny-GenImage: {calidad: numero de imagenes}. Dos de cada tres usan calidad 96.
CALIDADES_REALES = {25: 1, 30: 3, 34: 1, 38: 1, 40: 6, 45: 1, 50: 10, 52: 1, 53: 1, 54: 1, 55: 1,
                    59: 4, 60: 15, 61: 2, 62: 3, 63: 2, 65: 2, 67: 3, 68: 5, 69: 15, 70: 19, 72: 20,
                    73: 10, 74: 1, 75: 149, 76: 13, 77: 7, 78: 4, 79: 8, 80: 133, 81: 5, 82: 14,
                    84: 4, 85: 82, 86: 46, 87: 6, 88: 7, 89: 13, 90: 86, 91: 61, 92: 92, 93: 28,
                    94: 21, 95: 21, 96: 1983, 97: 17, 98: 8, 99: 39, 100: 25}
_Q = np.array(list(CALIDADES_REALES))
_P = np.cumsum(list(CALIDADES_REALES.values())) / sum(CALIDADES_REALES.values())


def _azar_por_ruta(ruta: str) -> float:
    h = hashlib.md5(Path(ruta).name.encode() + Path(ruta).parent.name.encode()).hexdigest()
    return int(h, 16) / 16 ** 32


def aplicar_jpeg(im, ruta: str, j) -> Image.Image:
    """Recompresion previa. j puede ser:
      - una calidad: todas las imagenes se recomprimen con ella;
      - "fA+B": las falsas se comprimen antes con calidad A y luego todas con B,
        de modo que reales y falsas llegan con doble compresion JPEG;
      - "frA-B+C": igual, pero la primera calidad de cada falsa se elige entre
        A y B (fija por imagen, a partir de su ruta), para que no haya una
        firma de calidad unica que delate a las falsas;
      - "fi+C": la primera calidad de cada falsa sigue la distribucion de las
        reales (CALIDADES_REALES), de modo que las dos clases llevan la misma
        compresion previa.
    La ultima compresion puede ser WEBP en lugar de JPEG: "wQ" o "fi+wQ"."""
    if not j:
        return im
    if isinstance(j, str) and j.startswith("f"):
        primera, b = j[1:].split("+")
        if primera == "i":
            a = int(_Q[np.searchsorted(_P, _azar_por_ruta(ruta))])
        elif primera.startswith("r"):
            lo, hi = map(int, primera[1:].split("-"))
            h = int(hashlib.md5(Path(ruta).name.encode() + Path(ruta).parent.name.encode()).hexdigest(), 16)
            a = lo + h % (hi - lo + 1)
        else:
            a = int(primera)
        if "Real" not in Path(ruta).parts:
            im = recomprimir_jpeg(im, a)
        return _recomprimir(im, b)
    return _recomprimir(im, str(j))


def _recomprimir(im: Image.Image, q: str) -> Image.Image:
    """Calidad JPEG ("90") o WEBP ("w80")."""
    if q.startswith("w"):
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="WEBP", quality=int(q[1:]))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    return recomprimir_jpeg(im, int(q))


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
    media = m.group(4) == "m"
    n, d = len(capas), capas.shape[-1]
    salida = np.empty((n, (1 if media else len(ls)) * len(tok) * d), dtype=np.float32)
    for i in range(0, n, 2000):  # por trozos, para no cargar todas las capas a la vez en float32
        bloque = np.asarray(capas[i:i + 2000, ls][:, :, tok], dtype=np.float32)  # n, L, T, d
        if media:
            bloque = bloque.mean(1, keepdims=True)
        salida[i:i + 2000] = bloque.reshape(len(bloque), -1)
    return salida


def rasgos_sel(df: pd.DataFrame, ex, sel: str, perturbacion: str = "original",
               jpeg_previo: int | str | None = None) -> np.ndarray:
    """Matriz de una seleccion de capas, desde la cache compacta (cache/seleccion) si existe.
    Si no, la calcula desde la cache completa (o extrayendo) y la guarda en la compacta."""
    if isinstance(ex, str):
        ex = CATALOGO[ex]
    clave = _clave(list(df.ruta), f"{ex.modelo}|{ex.pesos}|{ex.prep}|{ex.paso_capas}|{perturbacion}|{jpeg_previo}")
    f = CACHE_SEL / ex.nombre / f"{clave}_{sel}.npy"
    if f.exists():
        return np.asarray(np.load(f), dtype=np.float32)
    capas, final = rasgos(df, ex, perturbacion, jpeg_previo)
    X = seleccionar(capas, final, sel)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.npy")
    np.save(tmp, X.astype(np.float16))
    tmp.replace(f)
    return np.asarray(np.load(f), dtype=np.float32)  # igual que en las lecturas siguientes
