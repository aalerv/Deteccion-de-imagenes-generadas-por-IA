"""ResNet-50 preentrenada en ImageNet y afinada entera como clasificador binario."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms
from tqdm import tqdm

from .datos import REAL, abrir, perturbar, recomprimir_jpeg

MEDIA, DESV = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class _MinLado:
    """Amplia solo las imagenes con algun lado menor de 224 (BigGAN es 128x128).

    Al resto no se les cambia el tamano, para no borrar las huellas de
    alta frecuencia que deja el generador.
    """
    def __call__(self, im):
        w, h = im.size
        if min(w, h) >= 224:
            return im
        s = 224 / min(w, h)
        return im.resize((round(w * s), round(h * s)), Image.BILINEAR)


T_ENT = transforms.Compose([_MinLado(), transforms.RandomCrop(224), transforms.RandomHorizontalFlip(),
                            transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)])
T_PRU = transforms.Compose([_MinLado(), transforms.CenterCrop(224),
                            transforms.ToTensor(), transforms.Normalize(MEDIA, DESV)])


class _Conjunto(torch.utils.data.Dataset):
    def __init__(self, df, t, perturbacion="original", jpeg_previo=None):
        self.rutas = list(df.ruta)
        self.y = (df.generador != REAL).astype(np.float32).to_numpy()
        self.t, self.p, self.j = t, perturbacion, jpeg_previo

    def __len__(self):
        return len(self.rutas)

    def __getitem__(self, i):
        im = abrir(self.rutas[i])
        if self.j:
            im = recomprimir_jpeg(im, self.j)
        return self.t(perturbar(im, self.p)), self.y[i]


def _dispositivo():
    return "cuda" if torch.cuda.is_available() else "cpu"


def entrenar(ent: pd.DataFrame, cfg: dict, jpeg_previo: int | None = None) -> nn.Module:
    c = cfg["resnet50"]
    torch.manual_seed(cfg["semilla"])
    disp = _dispositivo()
    modelo = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    modelo.fc = nn.Linear(modelo.fc.in_features, 1)
    modelo.to(disp)

    conjunto = _Conjunto(ent, T_ENT, jpeg_previo=jpeg_previo)
    # Muestreo equilibrado: la mitad reales y la mitad falsas en cada epoca.
    y = conjunto.y
    pesos = np.where(y == 1, 0.5 / y.sum(), 0.5 / (len(y) - y.sum()))
    n = min(c["imagenes_por_epoca"], len(y))
    muestreo = torch.utils.data.WeightedRandomSampler(
        torch.as_tensor(pesos, dtype=torch.double), n, replacement=True,
        generator=torch.Generator().manual_seed(cfg["semilla"]))
    carga = torch.utils.data.DataLoader(conjunto, batch_size=c["lote"], sampler=muestreo,
                                        num_workers=c["trabajadores"], drop_last=True)
    opt = torch.optim.AdamW(modelo.parameters(), lr=c["lr"], weight_decay=1e-4)
    pasos = c["epocas"] * len(carga)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=c["lr"], total_steps=max(pasos, 1))
    escalador = torch.amp.GradScaler(enabled=disp == "cuda")
    perdida = nn.BCEWithLogitsLoss()
    modelo.train()
    for ep in range(c["epocas"]):
        total = 0.0
        for x, t in tqdm(carga, desc=f"resnet50 epoca {ep + 1}", leave=False):
            x, t = x.to(disp), t.to(disp)
            with torch.autocast(disp, enabled=disp == "cuda"):
                l = perdida(modelo(x).squeeze(1), t)
            opt.zero_grad(set_to_none=True)
            escalador.scale(l).backward()
            escalador.step(opt)
            escalador.update()
            sched.step()
            total += l.item()
        print(f"  epoca {ep + 1}: perdida media {total / max(len(carga), 1):.4f}")
    return modelo.eval()


@torch.no_grad()
def predecir(modelo: nn.Module, df: pd.DataFrame, cfg: dict, perturbacion: str) -> np.ndarray:
    disp = _dispositivo()
    carga = torch.utils.data.DataLoader(_Conjunto(df, T_PRU, perturbacion), batch_size=64,
                                        num_workers=cfg["resnet50"]["trabajadores"])
    salida = []
    for x, _ in tqdm(carga, desc=f"prediccion {perturbacion}", leave=False):
        with torch.autocast(disp, enabled=disp == "cuda"):
            salida.append(torch.sigmoid(modelo(x.to(disp)).float()).squeeze(1).cpu().numpy())
    return np.concatenate(salida)
