"""Entrena y evalua un detector con un protocolo.

Ejemplos:
    python scripts/experimento.py --metodo frecuencia --protocolo sd15
    python scripts/experimento.py --metodo clip --protocolo logo
    python scripts/experimento.py --metodo resnet50 --protocolo logo --homogeneizar
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import metricas, rasgos  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice, particiones  # noqa: E402


def lineal(metodo, cfg, indice, parts, perts, jpeg):
    extraer = rasgos.rasgos_frecuencia if metodo == "frecuencia" else rasgos.rasgos_clip
    train = indice[indice.particion == "train"].reset_index(drop=True)
    X_train = extraer(train, "original", cfg, jpeg)
    prueba = parts[0].prueba
    X_prueba = {p: extraer(prueba, p, cfg) for p in perts}
    for part in parts:
        mascara = train.ruta.isin(part.entrenamiento.ruta).to_numpy()
        y = (train.generador[mascara] != REAL).astype(int)
        clf = make_pipeline(StandardScaler(), LogisticRegression(
            C=cfg[metodo]["C"], class_weight="balanced", max_iter=5000))
        clf.fit(X_train[mascara], y)
        for p in perts:
            yield part, p, clf.predict_proba(X_prueba[p])[:, 1]


def red(cfg, parts, perts, jpeg):
    from detector_ia import resnet
    for part in parts:
        print(f"Entrenando ResNet-50 para {part.nombre} ({len(part.entrenamiento)} imagenes)")
        modelo = resnet.entrenar(part.entrenamiento, cfg, jpeg)
        for p in perts:
            yield part, p, resnet.predecir(modelo, part.prueba, cfg, p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metodo", required=True, choices=["frecuencia", "clip", "resnet50"])
    ap.add_argument("--protocolo", required=True, choices=["sd15", "logo"])
    ap.add_argument("--config", default=str(RAIZ / "configs" / "base.yaml"))
    ap.add_argument("--homogeneizar", action="store_true",
                    help="recomprime en JPEG todas las imagenes de entrenamiento")
    ap.add_argument("--salida", default=str(RAIZ / "resultados"))
    args = ap.parse_args()

    cfg = cargar_config(args.config)
    hom = args.homogeneizar or cfg["datos"]["homogeneizar_jpeg"]
    jpeg = cfg["datos"]["calidad_homogeneizar"] if hom else None
    indice = cargar_indice(cfg["datos"]["indice"])
    parts = particiones(indice, args.protocolo, cfg["datos"]["generadores"], cfg["semilla"])
    perts = cfg["perturbaciones"]

    t0 = time.time()
    it = red(cfg, parts, perts, jpeg) if args.metodo == "resnet50" else \
        lineal(args.metodo, cfg, indice, parts, perts, jpeg)
    tablas = []
    for part, p, prob in it:
        t = metricas.por_generador(part.prueba, prob, part.generadores_vistos)
        t.insert(0, "perturbacion", p)
        t.insert(0, "entrenado_con", part.nombre)
        tablas.append(t)
        no_vistos = t[(~t.visto)]
        if p == "original" and len(no_vistos):
            print(f"  {part.nombre}: no vistos exactitud {no_vistos.acc.mean():.4f}"
                  f" | F1 {no_vistos.f1.mean():.4f} | AUC {no_vistos.auc.mean():.4f}")
    res = pd.concat(tablas, ignore_index=True)
    res.insert(0, "homogeneizar_jpeg", bool(jpeg))
    res.insert(0, "protocolo", args.protocolo)
    res.insert(0, "metodo", args.metodo)
    sufijo = "_hjpeg" if jpeg else ""
    destino = Path(args.salida) / f"{args.metodo}_{args.protocolo}{sufijo}.csv"
    destino.parent.mkdir(parents=True, exist_ok=True)
    res.round(4).to_csv(destino, index=False)
    print(f"Guardado {destino} en {(time.time() - t0) / 60:.1f} min")
