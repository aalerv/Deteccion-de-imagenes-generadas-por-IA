"""Afinado parcial de una red preentrenada (los ultimos bloques y una cabeza lineal).

Los aumentos se aplican por igual a reales y falsas, asi que el formato del
archivo (JPEG frente a PNG) deja de servir como atajo:
  - las falsas se comprimen antes en JPEG (calidad 75-98) para que, como las
    reales de ImageNet, lleguen ya comprimidas una vez (si no, la doble
    compresion delataria a las reales),
  - JPEG aleatorio (calidad 60-100) con probabilidad p_jpeg,
  - desenfoque gaussiano con probabilidad p_desenfoque,
  - recorte aleatorio y volteo horizontal.
"""
from __future__ import annotations

import io
import random
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch import nn
from torchvision import transforms
from tqdm import tqdm

from . import extractores
from .datos import REAL, abrir, perturbar


class Aumento:
    def __init__(self, p_jpeg=0.5, p_desenfoque=0.2, calidad=(60, 100)):
        self.p_jpeg, self.p_desenfoque, self.calidad = p_jpeg, p_desenfoque, calidad

    def __call__(self, im, falsa: bool = False):
        if falsa:
            im = _jpeg(im, random.randint(75, 98))
        if random.random() < self.p_desenfoque:
            im = im.filter(ImageFilter.GaussianBlur(random.uniform(0.1, 2.0)))
        if random.random() < self.p_jpeg:
            im = _jpeg(im, random.randint(*self.calidad))
        return im


def _jpeg(im, calidad):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=calidad)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class _Conjunto(torch.utils.data.Dataset):
    def __init__(self, rutas, y, t, aumento=None, perturbacion="original", jpeg_previo=None):
        self.rutas, self.y, self.t, self.a, self.p = list(rutas), np.asarray(y, np.float32), t, aumento, perturbacion
        self.j = jpeg_previo

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        im = extractores.aplicar_jpeg(abrir(self.rutas[i]), self.rutas[i], self.j)
        im = perturbar(im, self.p)
        if self.a is not None:
            im = self.a(im, bool(self.y[i]))
        return self.t(im), self.y[i]


class Afinable(nn.Module):
    """Red de open_clip o timm con los ultimos `bloques` entrenables y una cabeza."""

    def __init__(self, extractor: str, bloques: int):
        super().__init__()
        ex = extractores.CATALOGO[extractor]
        self.ex = ex
        if ex.fuente == "open_clip":
            import open_clip
            modelo, _, prep = open_clip.create_model_and_transforms(ex.modelo, pretrained=ex.pesos)
            self.red = modelo.visual
            lista = (self.red.transformer.resblocks if hasattr(self.red, "transformer")
                     else self.red.trunk.blocks)
            dim = modelo.visual.output_dim
        else:
            import timm
            self.red = timm.create_model(ex.modelo, pretrained=True, num_classes=0, **ex.extra)
            cfg = timm.data.resolve_data_config(model=self.red)
            if "img_size" in ex.extra:
                cfg["input_size"] = (3, ex.extra["img_size"], ex.extra["img_size"])
            prep = timm.data.create_transform(**cfg)
            lista = self.red.blocks
            dim = self.red.num_features
        media, desv, lado = extractores._normalizacion(prep)
        self.prep_val = prep if ex.prep == "nativo" else transforms.Compose(
            [extractores.MinLadoRecorte(lado), transforms.ToTensor(), transforms.Normalize(media, desv)])
        # entrenamiento: como validacion pero con recorte aleatorio y volteo
        self.prep_ent = transforms.Compose([
            extractores.MinLadoRecorte(lado) if ex.prep == "recorte" else transforms.Resize(lado, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomCrop(lado), transforms.RandomHorizontalFlip(),
            transforms.ToTensor(), transforms.Normalize(media, desv)])
        for p in self.red.parameters():
            p.requires_grad = False
        entrenables = list(lista)[-bloques:] if bloques > 0 else []
        for b in entrenables:
            for p in b.parameters():
                p.requires_grad = True
        # capas finales tras los bloques (normalizacion y proyeccion)
        for nombre in ("ln_post", "proj", "norm", "fc_norm", "head", "attn_pool"):
            obj = getattr(self.red, nombre, None)
            if obj is None:
                obj = getattr(getattr(self.red, "trunk", None), nombre, None)
            if isinstance(obj, nn.Module):
                for p in obj.parameters():
                    p.requires_grad = bloques > 0
            elif isinstance(obj, nn.Parameter):
                obj.requires_grad = bloques > 0
        self.cabeza = nn.Linear(dim, 1)

    def forward(self, x):
        f = self.red(x)
        f = nn.functional.normalize(f.float(), dim=-1) * 10
        return self.cabeza(f).squeeze(1)


def entrenar(ent: pd.DataFrame, extractor: str, bloques: int = 4, epocas: int = 2,
             lote: int = 32, lr: float = 2e-5, lr_cabeza: float = 1e-3, p_jpeg: float = 0.5,
             p_desenfoque: float = 0.2, trabajadores: int = 8, semilla: int = 0,
             imagenes_por_epoca: int | None = None) -> Afinable:
    torch.manual_seed(semilla)
    random.seed(semilla)
    disp = "cuda"
    m = Afinable(extractor, bloques).to(disp)
    y = (ent.generador != REAL).astype(np.float32).to_numpy()
    conj = _Conjunto(ent.ruta, y, m.prep_ent, Aumento(p_jpeg, p_desenfoque))
    n = imagenes_por_epoca or len(conj)
    muestreo = torch.utils.data.RandomSampler(conj, replacement=n != len(conj), num_samples=n,
                                              generator=torch.Generator().manual_seed(semilla))
    carga = torch.utils.data.DataLoader(conj, batch_size=lote, sampler=muestreo, drop_last=True,
                                        num_workers=trabajadores, persistent_workers=True)
    grupos = [{"params": [p for p in m.red.parameters() if p.requires_grad], "lr": lr},
              {"params": list(m.cabeza.parameters()), "lr": lr_cabeza}]
    grupos = [g for g in grupos if g["params"]]
    opt = torch.optim.AdamW(grupos, weight_decay=0.05)
    pasos = epocas * len(carga)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[g["lr"] for g in opt.param_groups],
                                                total_steps=pasos, pct_start=0.1)
    escalador = torch.amp.GradScaler()
    perdida = nn.BCEWithLogitsLoss()
    m.train()
    t0 = time.time()
    for ep in range(epocas):
        total = 0.0
        for x, t in tqdm(carga, desc=f"afinado epoca {ep + 1}", leave=False, mininterval=30):
            x, t = x.to(disp, non_blocking=True), t.to(disp)
            with torch.autocast("cuda", dtype=torch.float16):
                l = perdida(m(x), t)
            opt.zero_grad(set_to_none=True)
            escalador.scale(l).backward()
            escalador.step(opt)
            escalador.update()
            sched.step()
            total += l.item()
        print(f"  epoca {ep + 1}: perdida {total / len(carga):.4f} ({(time.time() - t0) / 60:.1f} min)",
              flush=True)
    return m.eval()


@torch.no_grad()
def predecir(m: Afinable, rutas, perturbacion: str = "original", lote: int = 64,
             trabajadores: int = 8, volteo: bool = False, jpeg_previo=None) -> np.ndarray:
    conj = _Conjunto(rutas, np.zeros(len(rutas)), m.prep_val, None, perturbacion, jpeg_previo)
    carga = torch.utils.data.DataLoader(conj, batch_size=lote, num_workers=trabajadores)
    salida = []
    for x, _ in tqdm(carga, desc=f"prediccion {perturbacion}", leave=False, mininterval=30):
        x = x.to("cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            p = torch.sigmoid(m(x).float())
            if volteo:
                p = (p + torch.sigmoid(m(torch.flip(x, dims=[3])).float())) / 2
        salida.append(p.cpu().numpy())
    return np.concatenate(salida)
