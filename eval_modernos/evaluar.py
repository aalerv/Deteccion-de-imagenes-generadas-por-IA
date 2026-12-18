"""Mide el detector publicado (modelos/detector.pt) con los generadores de eval_modernos.

Solo inferencia, por lotes pequenos. Tres condiciones:
  - original: los archivos tal como vienen de OpenFake;
  - jpeg90: todo recomprimido en JPEG 90, para que el formato no delate la clase
    (las reales de LAION son JPEG y muchas falsas son PNG);
  - max1mp: toda imagen de mas de 1,5 megapixeles se reduce (Lanczos) a 1 MP y
    despues se evalua tal cual. Es un diagnostico: las fotos de Pexels llegan a 65 MP
    y el recorte de 224 px sin reducir de una foto asi no se parece a nada del
    entrenamiento (ImageNet, ~0,2 MP). La regla depende solo del tamano, no de la clase.

Ademas de las reales mezcladas (LAION y Pexels) se da la tabla con solo LAION.

Por generador: sus n falsas frente a n reales (la misma permutacion fija para
todos, como en src/detector_ia/metricas.py), clase positiva la falsa.

Uso:
    python eval_modernos/evaluar.py
"""
import argparse
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ / "src"))
from detector_ia.detector import Detector  # noqa: E402

Image.MAX_IMAGE_PIXELS = None


MAX_PX, OBJETIVO_PX = 1_500_000, 1_000_000


def abrir(ruta: Path, jpeg: int | None, reducir: bool = False) -> Image.Image:
    im = Image.open(ruta).convert("RGB")
    if reducir and im.width * im.height > MAX_PX:
        f = (OBJETIVO_PX / (im.width * im.height)) ** 0.5
        im = im.resize((round(im.width * f), round(im.height * f)), Image.LANCZOS)
    if jpeg:
        b = io.BytesIO()
        im.save(b, "JPEG", quality=jpeg)
        im = Image.open(io.BytesIO(b.getvalue())).convert("RGB")
    return im


def probabilidades(det: Detector, indice: pd.DataFrame, jpeg: int | None, lote: int,
                   reducir: bool = False) -> np.ndarray:
    salida = []
    t0 = time.time()
    for i in range(0, len(indice), lote):
        ims = [abrir(AQUI / "datos" / a, jpeg, reducir) for a in indice.archivo.iloc[i:i + lote]]
        salida.append(det.probabilidades(ims))
        if (i // lote) % 20 == 0:
            print(f"  jpeg={jpeg} {i + len(ims)}/{len(indice)} {time.time() - t0:.0f}s", flush=True)
    return np.concatenate(salida)


def metricas(y, p, umbral):
    pred = (p >= umbral).astype(int)
    return {"acc": float(np.mean(pred == y)), "f1": f1_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p), "acc_real": float(np.mean(pred[y == 0] == 0)),
            "acc_falsa": float(np.mean(pred[y == 1] == 1))}


def tabla(indice: pd.DataFrame, p: np.ndarray, umbral: float, semilla: int = 0) -> pd.DataFrame:
    es_real = (indice.generador == "real").to_numpy()
    p_reales = p[es_real][np.random.default_rng(semilla).permutation(es_real.sum())]
    filas = []
    for gen in list(dict.fromkeys(indice.generador[~es_real])):
        p_fake = p[(indice.generador == gen).to_numpy()]
        p_real = p_reales[:len(p_fake)]
        y = np.r_[np.zeros(len(p_real)), np.ones(len(p_fake))]
        filas.append({"generador": gen, **metricas(y, np.r_[p_real, p_fake], umbral),
                      "n_real": len(p_real), "n_falsa": len(p_fake)})
    p_fake = p[~es_real][np.random.default_rng(semilla + 1).permutation((~es_real).sum())]
    n = min(len(p_fake), len(p_reales))
    y = np.r_[np.zeros(n), np.ones(n)]
    filas.append({"generador": "TODOS", **metricas(y, np.r_[p_reales[:n], p_fake[:n]], umbral),
                  "n_real": n, "n_falsa": n})
    return pd.DataFrame(filas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default=str(RAIZ / "modelos" / "detector.pt"))
    ap.add_argument("--lote", type=int, default=16)
    args = ap.parse_args()

    indice = pd.read_csv(AQUI / "indice.csv")
    det = Detector.cargar(args.modelo)
    print(f"detector {det.nombre}, umbral {det.umbral}, {det.disp}, {len(indice)} imagenes", flush=True)

    ruta_p = AQUI / "probabilidades.csv"
    probs = pd.read_csv(ruta_p) if ruta_p.exists() else indice[["row_id", "generador"]].copy()
    resultados = []
    for nombre, jpeg, reducir in [("original", None, False), ("jpeg90", 90, False), ("max1mp", None, True)]:
        if nombre not in probs or probs[nombre].isna().any() or len(probs) != len(indice):
            probs = probs if len(probs) == len(indice) else indice[["row_id", "generador"]].copy()
            probs[nombre] = probabilidades(det, indice, jpeg, args.lote, reducir)
            probs.to_csv(ruta_p, index=False)
        for reales, sub in [("laion+pexels", indice), ("laion", indice[indice.fuente != "pexels"])]:
            t = tabla(sub, probs.loc[sub.index, nombre].to_numpy(), det.umbral)
            t.insert(1, "condicion", nombre)
            t.insert(2, "reales", reales)
            resultados.append(t)
        torch.cuda.empty_cache()
    res = pd.concat(resultados)
    res.to_csv(AQUI / "resultados.csv", index=False, float_format="%.4f")
    for reales in ["laion+pexels", "laion"]:
        piv = res[res.reales == reales].pivot_table(index="generador", columns="condicion",
                                                    values=["acc", "f1", "auc"], sort=False)
        print(f"\nreales: {reales}\n" + piv.round(3).to_string())


if __name__ == "__main__":
    main()
