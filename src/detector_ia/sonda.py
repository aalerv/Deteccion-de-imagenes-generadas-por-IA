"""Cabezas sobre rasgos congelados, entrenadas en la GPU en segundos.

- Regresion logistica con L2 (LBFGS a lote completo) sobre rasgos estandarizados.
- MLP pequena con una capa oculta, dropout y AdamW.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

DISP = "cuda" if torch.cuda.is_available() else "cpu"


class Estandarizador:
    def __init__(self, X: torch.Tensor):
        self.media = X.mean(0, keepdim=True)
        self.desv = X.std(0, keepdim=True).clamp_min(1e-6)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        return (X - self.media) / self.desv


def _tensor(X) -> torch.Tensor:
    if isinstance(X, torch.Tensor):
        return X.to(DISP, torch.float32)
    return torch.as_tensor(np.asarray(X, dtype=np.float32), device=DISP)


class Logistica:
    """Regresion logistica L2. C tiene el mismo sentido que en scikit-learn."""

    def __init__(self, C: float = 1.0, max_iter: int = 300):
        self.C, self.max_iter = C, max_iter

    def fit(self, X, y):
        X, y = _tensor(X), _tensor(y)
        self.est = Estandarizador(X)
        X = self.est(X)
        n, d = X.shape
        self.w = torch.zeros(d, device=DISP, requires_grad=True)
        self.b = torch.zeros(1, device=DISP, requires_grad=True)
        opt = torch.optim.LBFGS([self.w, self.b], lr=1, max_iter=self.max_iter,
                                history_size=20, line_search_fn="strong_wolfe",
                                tolerance_grad=1e-6, tolerance_change=1e-9)
        lam = 1.0 / (self.C * n)
        perdida = nn.BCEWithLogitsLoss()

        def cierre():
            opt.zero_grad()
            l = perdida(X @ self.w + self.b, y) + 0.5 * lam * (self.w ** 2).sum()
            l.backward()
            return l
        opt.step(cierre)
        return self

    @torch.no_grad()
    def decision(self, X) -> torch.Tensor:
        return self.est(_tensor(X)) @ self.w + self.b

    def predict_proba(self, X) -> np.ndarray:
        return torch.sigmoid(self.decision(X)).cpu().numpy()


class MLP:
    def __init__(self, oculta: int = 512, dropout: float = 0.5, wd: float = 1e-2,
                 epocas: int = 30, lr: float = 1e-3, semilla: int = 0):
        self.oculta, self.dropout, self.wd = oculta, dropout, wd
        self.epocas, self.lr, self.semilla = epocas, lr, semilla

    def fit(self, X, y):
        torch.manual_seed(self.semilla)
        X, y = _tensor(X), _tensor(y)
        self.est = Estandarizador(X)
        X = self.est(X)
        d = X.shape[1]
        self.red = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, self.oculta), nn.GELU(),
                                 nn.Dropout(self.dropout), nn.Linear(self.oculta, 1)).to(DISP)
        opt = torch.optim.AdamW(self.red.parameters(), lr=self.lr, weight_decay=self.wd)
        n, lote = len(X), 256
        pasos = self.epocas * ((n + lote - 1) // lote)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.lr, total_steps=pasos)
        perdida = nn.BCEWithLogitsLoss()
        g = torch.Generator(device=DISP).manual_seed(self.semilla)
        self.red.train()
        for _ in range(self.epocas):
            orden = torch.randperm(n, device=DISP, generator=g)
            for i in range(0, n, lote):
                idx = orden[i:i + lote]
                l = perdida(self.red(X[idx]).squeeze(1), y[idx])
                opt.zero_grad(set_to_none=True)
                l.backward()
                opt.step()
                sched.step()
        self.red.eval()
        return self

    @torch.no_grad()
    def decision(self, X) -> torch.Tensor:
        return self.red(self.est(_tensor(X))).squeeze(1)

    def predict_proba(self, X) -> np.ndarray:
        return torch.sigmoid(self.decision(X)).cpu().numpy()


def logistica_lote(X: torch.Tensor, Y: torch.Tensor, C: float, max_iter: int = 300):
    """Ajusta k regresiones logisticas independientes a la vez.

    X: (k, n, d) en la GPU, Y: (k, n). La suma de las k perdidas se separa en
    problemas independientes, asi que optimizarla de golpe da los mismos
    minimos que ajustarlas una a una. Devuelve una funcion de prediccion que
    recibe (m, d) y da probabilidades (k, m).
    """
    k, n, d = X.shape
    media = X.mean(1, keepdim=True)
    desv = X.std(1, keepdim=True).clamp_min(1e-6)
    Z = X.sub_(media).div_(desv)  # en el sitio: evita duplicar el bloque en la GPU
    w = torch.zeros(k, d, device=X.device, requires_grad=True)
    b = torch.zeros(k, 1, device=X.device, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], lr=1, max_iter=max_iter, history_size=20,
                            line_search_fn="strong_wolfe", tolerance_grad=1e-6,
                            tolerance_change=1e-10)
    lam = 1.0 / (C * n)

    def cierre():
        opt.zero_grad()
        logit = torch.einsum("knd,kd->kn", Z, w) + b
        l = nn.functional.binary_cross_entropy_with_logits(logit, Y, reduction="none").mean(1)
        l = (l + 0.5 * lam * (w ** 2).sum(1)).sum()
        l.backward()
        return l
    opt.step(cierre)
    w, b = w.detach(), b.detach()

    @torch.no_grad()
    def predecir(Xe: torch.Tensor, q: int | None = None) -> torch.Tensor:
        if q is not None:  # solo el ajuste q: (m,)
            return torch.sigmoid(((Xe - media[q]) / desv[q]) @ w[q] + b[q])
        Ze = (Xe.unsqueeze(0) - media) / desv  # k, m, d
        return torch.sigmoid(torch.einsum("kmd,kd->km", Ze, w) + b)
    return predecir


def crear(cabeza: dict):
    tipo = cabeza.get("tipo", "logistica")
    params = {k: v for k, v in cabeza.items() if k != "tipo"}
    return Logistica(**params) if tipo == "logistica" else MLP(**params)
