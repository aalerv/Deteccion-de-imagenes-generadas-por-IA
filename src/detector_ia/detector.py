"""Detector listo para usar: rasgos congelados + cabezas entrenadas, guardado en un archivo.

Lo usan la app de Streamlit y la API. Un detector es una lista de miembros
(rasgo, cabeza); la probabilidad final es la media de sus probabilidades. Opcionalmente
lleva ademas un CLIP afinado con LoRA (paquete["lora"]): entonces la probabilidad final es
(1 - peso) * media de las cabezas + peso * probabilidad del LoRA.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import extractores, sonda
from .rasgos import espectro_radial

UMBRAL = 0.5  # por defecto; el detector guardado lleva el umbral elegido en validacion


def _estado_cabeza(m) -> dict:
    if isinstance(m, sonda.Logistica):
        return {"tipo": "logistica", "media": m.est.media.cpu(), "desv": m.est.desv.cpu(),
                "w": m.w.detach().cpu(), "b": m.b.detach().cpu()}
    return {"tipo": "mlp", "media": m.est.media.cpu(), "desv": m.est.desv.cpu(),
            "red": {k: v.cpu() for k, v in m.red.state_dict().items()},
            "oculta": m.oculta, "dropout": m.dropout}


class _Cabeza:
    def __init__(self, e: dict, disp: str):
        self.tipo = e["tipo"]
        self.media, self.desv = e["media"].to(disp), e["desv"].to(disp)
        if self.tipo == "logistica":
            self.w, self.b = e["w"].to(disp), e["b"].to(disp)
        else:
            d = self.media.shape[1]
            from torch import nn
            self.red = nn.Sequential(nn.Dropout(0.1), nn.Linear(d, e["oculta"]), nn.GELU(),
                                     nn.Dropout(e["dropout"]), nn.Linear(e["oculta"], 1))
            self.red.load_state_dict(e["red"])
            self.red.to(disp).eval()

    @torch.no_grad()
    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        Z = (X - self.media) / self.desv
        logit = Z @ self.w + self.b if self.tipo == "logistica" else self.red(Z).squeeze(1)
        return torch.sigmoid(logit)


class Detector:
    def __init__(self, paquete: dict):
        self.nombre = paquete["nombre"]
        self.miembros = paquete["miembros"]  # [(rasgo, estado_cabeza)]
        self.lado_frecuencia = paquete.get("lado_frecuencia", 256)
        self.umbral = float(paquete.get("umbral", UMBRAL))
        # calibracion de Platt (ajustada en validacion): p_cal = sigmoide(a * logit(p) + b)
        self.calibracion = paquete.get("calibracion")
        # franja de duda en probabilidad sin calibrar: dentro de [bajo, alto) el veredicto es "dudosa"
        self.franja = tuple(paquete["franja"]) if paquete.get("franja") else None
        self.disp = "cuda" if torch.cuda.is_available() else "cpu"
        self.cabezas = [_Cabeza(e, self.disp) for _, e in self.miembros]
        self.redes = {}
        for rasgo, _ in self.miembros:
            for parte in rasgo.split("+"):
                if parte != "frecuencia":
                    ext = parte.split(":")[0]
                    if ext not in self.redes:
                        self.redes[ext] = extractores._Red(extractores.CATALOGO[ext], self.disp)
        self.lora, self.peso_lora = None, 0.0
        if paquete.get("lora"):
            from . import lora
            L = paquete["lora"]
            a = L["args"]
            m = lora.ClipLoRA(capa=a["capa"], desde=a["desde"], rango=a["rango"])
            falta = m.load_state_dict(L["estado"], strict=False)
            assert not falta.unexpected_keys, falta.unexpected_keys
            self.lora = m.to(self.disp).eval()
            self.peso_lora = float(L["peso"])

    @classmethod
    def cargar(cls, ruta: str | Path) -> "Detector":
        return cls(torch.load(ruta, map_location="cpu", weights_only=False))

    @staticmethod
    def guardar(ruta: str | Path, nombre: str, miembros_entrenados: list, lado_frecuencia: int = 256,
                umbral: float = UMBRAL, calibracion: dict | None = None, franja: tuple | None = None,
                lora: dict | None = None):
        """miembros_entrenados: [(rasgo, cabeza ajustada de sonda o su estado ya guardado)].
        lora: {"args": {...capa, desde, rango}, "estado": parametros entrenables, "peso": float}."""
        paquete = {"nombre": nombre, "lado_frecuencia": lado_frecuencia, "umbral": umbral,
                   "calibracion": calibracion, "franja": list(franja) if franja else None,
                   "miembros": [(r, m if isinstance(m, dict) else _estado_cabeza(m)) for r, m in miembros_entrenados],
                   "lora": lora}
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        torch.save(paquete, ruta)

    def calibrar(self, p):
        """Probabilidad calibrada (la que se muestra). Sin calibracion, la misma."""
        p = np.asarray(p, dtype=np.float64)
        if not self.calibracion:
            return p
        z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1))
        return 1 / (1 + np.exp(-(self.calibracion["a"] * z + self.calibracion["b"])))

    def veredicto(self, p: float) -> str:
        """'ia', 'real' o 'dudosa' a partir de la probabilidad sin calibrar."""
        if self.franja and self.franja[0] <= p < self.franja[1]:
            return "dudosa"
        return "ia" if p >= self.umbral else "real"

    @torch.no_grad()
    def probabilidades(self, imagenes: list[Image.Image]) -> np.ndarray:
        """Probabilidad de que cada imagen (RGB) sea generada por IA."""
        salidas = {}
        for ext, red in self.redes.items():
            x = torch.stack([red.transform(im) for im in imagenes])
            capas, final = red(x)
            salidas[ext] = (None if capas is None else capas.cpu().numpy(), final.cpu().numpy())
        probs = []
        for (rasgo, _), cabeza in zip(self.miembros, self.cabezas):
            partes = []
            for parte in rasgo.split("+"):
                if parte == "frecuencia":
                    partes.append(np.stack([espectro_radial(im, self.lado_frecuencia) for im in imagenes]))
                else:
                    ext, sel = parte.split(":")
                    capas, final = salidas[ext]
                    partes.append(extractores.seleccionar(capas, final, sel))
            X = torch.as_tensor(np.concatenate(partes, 1), dtype=torch.float32, device=self.disp)
            probs.append(cabeza(X).cpu().numpy())
        p = np.mean(probs, 0)
        if self.lora is not None:
            x = torch.stack([self.lora.prep(im) for im in imagenes]).to(self.disp)
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.disp == "cuda"):
                pl = torch.sigmoid(self.lora(x).float()).cpu().numpy()
            p = (1 - self.peso_lora) * p + self.peso_lora * pl
        return p
