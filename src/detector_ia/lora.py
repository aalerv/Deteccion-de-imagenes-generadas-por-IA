"""Afinado eficiente de CLIP con LoRA y cabeza sobre una capa intermedia.

La sonda lineal usa el token de clase de la capa 13 de CLIP congelado. Aqui se
anaden matrices de rango bajo (LoRA) a las MLP de los bloques intermedios y se
entrena una cabeza lineal sobre ese mismo token, de modo que la red puede
ajustar ligeramente sus rasgos sin olvidar lo aprendido en el preentrenamiento.
La red se corta tras el bloque de la cabeza: los bloques siguientes no se usan.

Aumentos (iguales para reales y falsas, como la mezcla de la sonda):
  - la mitad de las veces la imagen entra tal cual y la otra mitad con doble
    JPEG (las falsas con una primera calidad como la de las reales y despues
    todas en JPEG 90);
  - con probabilidad p_reducir se reduce a un tamano entre el 40 y el 80 %;
  - volteo horizontal.
"""
from __future__ import annotations

import math
import random
import time

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

from . import extractores
from .datos import abrir

DISP = "cuda" if torch.cuda.is_available() else "cpu"


class LoRA(nn.Module):
    """Envuelve una capa lineal: y = W x + (B A x) * escala, con W congelada."""

    def __init__(self, base: nn.Linear, rango: int = 8, alfa: float = 16.0):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.empty(rango, base.in_features))
        self.b = nn.Parameter(torch.zeros(base.out_features, rango))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.escala = alfa / rango

    def forward(self, x):
        return self.base(x) + (x @ self.a.t().to(x.dtype)) @ self.b.t().to(x.dtype) * self.escala


class ClipLoRA(nn.Module):
    def __init__(self, extractor: str = "clip_L14q", capa: int = 13, desde: int = 6, rango: int = 8):
        super().__init__()
        import open_clip
        ex = extractores.CATALOGO[extractor]
        modelo, _, prep = open_clip.create_model_and_transforms(ex.modelo, pretrained=ex.pesos, **ex.extra)
        v = modelo.visual
        self.v = v
        self.capa, self.desde = capa, desde
        self.bloques = v.transformer.resblocks[:capa + 1]
        self.batch_first = getattr(v.transformer, "batch_first", True)
        for p in v.parameters():
            p.requires_grad = False
        for b in self.bloques[desde:]:
            b.mlp.c_fc = LoRA(b.mlp.c_fc, rango)
            b.mlp.c_proj = LoRA(b.mlp.c_proj, rango)
        dim = v.transformer.width
        self.norma = nn.LayerNorm(dim)
        self.cabeza = nn.Linear(dim, 1)
        media, desv, lado = extractores._normalizacion(prep)
        self.prep = prep if ex.prep == "nativo" else None
        self.lado = lado

    def _entrada(self, x):
        v = self.v
        x = v.conv1(x)
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        cls = v.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        x = torch.cat([cls, x], dim=1) + v.positional_embedding.to(x.dtype)
        return v.ln_pre(x)

    def forward(self, x):
        with torch.no_grad():
            h = self._entrada(x)
            if not self.batch_first:
                h = h.transpose(0, 1)
            for b in self.bloques[:self.desde]:
                h = b(h)
        for b in self.bloques[self.desde:]:
            h = b(h)
        cls = h[:, 0] if self.batch_first else h[0]
        return self.cabeza(self.norma(cls.float())).squeeze(1)

    def entrenables(self):
        return [p for p in self.parameters() if p.requires_grad]


class _Conjunto(torch.utils.data.Dataset):
    def __init__(self, rutas, y, transform, entrenamiento: bool, jpeg_previo=None, p_reducir=0.3):
        self.rutas, self.y, self.t = list(rutas), np.asarray(y, np.float32), transform
        self.ent, self.j, self.p_reducir = entrenamiento, jpeg_previo, p_reducir

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        ruta = self.rutas[i]
        im = abrir(ruta)
        if self.ent:
            if random.random() < 0.5:
                im = extractores.aplicar_jpeg(im, ruta, "fi+90")
            if random.random() < self.p_reducir:
                f = random.uniform(0.4, 0.8)
                w, h = im.size
                im = im.resize((max(32, round(w * f)), max(32, round(h * f))), resample=3)
            if random.random() < 0.5:
                im = im.transpose(0)  # volteo horizontal
        else:
            im = extractores.aplicar_jpeg(im, ruta, self.j)
        return self.t(im), self.y[i]


def entrenar(rutas, y, epocas: int = 3, lote: int = 32, lr: float = 3e-4, lr_cabeza: float = 1e-3,
             rango: int = 8, desde: int = 6, capa: int = 13, p_reducir: float = 0.3,
             trabajadores: int = 8, semilla: int = 0) -> ClipLoRA:
    torch.manual_seed(semilla)
    random.seed(semilla)
    m = ClipLoRA(capa=capa, desde=desde, rango=rango).to(DISP)
    conj = _Conjunto(rutas, y, m.prep, True, p_reducir=p_reducir)
    carga = torch.utils.data.DataLoader(conj, batch_size=lote, shuffle=True, drop_last=True,
                                        num_workers=trabajadores, persistent_workers=True,
                                        generator=torch.Generator().manual_seed(semilla))
    lora = [p for n, p in m.named_parameters() if p.requires_grad and not n.startswith(("cabeza", "norma"))]
    cab = list(m.cabeza.parameters()) + list(m.norma.parameters())
    opt = torch.optim.AdamW([{"params": lora, "lr": lr}, {"params": cab, "lr": lr_cabeza}], weight_decay=0.01)
    pasos = epocas * len(carga)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_cabeza], total_steps=pasos, pct_start=0.1)
    escalador = torch.amp.GradScaler()
    perdida = nn.BCEWithLogitsLoss()
    m.train()
    t0 = time.time()
    for ep in range(epocas):
        total = 0.0
        for x, t in tqdm(carga, desc=f"LoRA epoca {ep + 1}", leave=False, mininterval=30):
            x, t = x.to(DISP, non_blocking=True), t.to(DISP)
            with torch.autocast("cuda", dtype=torch.float16):
                l = perdida(m(x), t)
            opt.zero_grad(set_to_none=True)
            escalador.scale(l).backward()
            escalador.step(opt)
            escalador.update()
            sched.step()
            total += l.item()
        print(f"  epoca {ep + 1}: perdida {total / len(carga):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return m.eval()


@torch.no_grad()
def predecir(m: ClipLoRA, rutas, jpeg_previo=None, lote: int = 64, trabajadores: int = 8) -> np.ndarray:
    conj = _Conjunto(rutas, np.zeros(len(rutas)), m.prep, False, jpeg_previo)
    carga = torch.utils.data.DataLoader(conj, batch_size=lote, num_workers=trabajadores)
    salida = []
    for x, _ in tqdm(carga, desc="LoRA prediccion", leave=False, mininterval=30):
        with torch.autocast("cuda", dtype=torch.float16):
            salida.append(torch.sigmoid(m(x.to(DISP)).float()).cpu().numpy())
    return np.concatenate(salida)
