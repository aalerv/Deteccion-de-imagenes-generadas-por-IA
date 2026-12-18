"""Entrena el detector de la app y de la API con los siete generadores.

Usa la configuracion con mejor exactitud global en la validacion
(resultados/busqueda_validacion.csv: media de la validacion con doble JPEG y
de la validacion con los archivos originales) salvo que se pase
--config. Entrena con todas las falsas de train y tantas reales como falsas,
cada imagen tal cual y con doble JPEG (la mezcla de la busqueda), elige el
umbral de decision en la validacion y guarda modelos/detector.pt.

    python scripts/entrenar_app.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from detector_ia import busqueda as B, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import Detector  # noqa: E402
from evaluar_final import UMBRALES, candidatos, leer_config, umbral_validado  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--nombre", default="ensemble CLIP ViT-L/14 (capas intermedias)")
    ap.add_argument("--jpeg", default=B.MEZCLA, help="condiciones de los rasgos de entrenamiento")
    ap.add_argument("--umbral", default="validado", help="umbral de decision o 'validado'")
    ap.add_argument("--destino", default=str(RAIZ / "modelos" / "detector.pt"))
    ap.add_argument("--modernas", type=float, default=0.0,
                    help="fraccion de reales de entrenamiento que son modernas (Unsplash y COCO)")
    args = ap.parse_args()
    if args.jpeg in ("0", ""):
        args.jpeg = None

    cfg = cargar_config()
    banco = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    if args.config:
        miembros = leer_config(args.config)
    else:
        c = candidatos(None, args.jpeg, "ambas")
        miembros = leer_config(c.loc[c.acc.idxmax(), "config"])
        print(f"Mejor en validacion: {c.acc.max():.4f}")
    print("Configuracion:", B.nombre_config(miembros))
    bm = None
    if args.modernas > 0:
        from detector_ia import modernas as M
        bm = M.BancoModerno(banco)
    if args.umbral == "validado" and bm is not None:
        # media de la puntuacion (ImageNet y modernas) con doble JPEG y con originales
        tabla = {}
        for je in (None, 0):
            for u, r in bm.validar(miembros, args.jpeg, args.modernas, je, umbrales=UMBRALES).items():
                tabla.setdefault(u, []).append(r["puntuacion"])
        umbral = max(tabla, key=lambda u: np.mean(tabla[u]))
        print(f"Umbral elegido en validacion: {umbral} (puntuacion {np.mean(tabla[umbral]):.4f})")
    elif args.umbral == "validado":
        umbral, acc = umbral_validado(banco, miembros, args.jpeg, "acc")
        print(f"Umbral elegido en validacion: {umbral} (exactitud {acc:.4f})")
    else:
        umbral = float(args.umbral)

    tr = banco.train
    falsas = np.flatnonzero((tr.generador != REAL).to_numpy())
    reales = np.flatnonzero((tr.generador == REAL).to_numpy())
    # con reales modernas: se usan las de entrenamiento y validacion (nunca las de prueba)
    mod = np.array([], dtype=int)
    if bm is not None:
        mod = np.r_[bm.mod_ent, bm.mod_val]
        mod = np.random.default_rng(cfg["semilla"]).permutation(mod)[:int(round(args.modernas * len(falsas)))]
    reales = np.random.default_rng(cfg["semilla"]).permutation(reales)[:len(falsas) - len(mod)]
    idx = np.r_[reales, falsas]
    y = np.r_[np.zeros(len(reales)), np.ones(len(falsas))].astype(np.float32)
    print(f"Entrenamiento: {len(reales)} reales de ImageNet, {len(mod)} modernas, {len(falsas)} falsas")
    entrenados = []
    for rasgo, cab in miembros:
        datos = bm.entrenamiento(rasgo, idx, y, mod, args.jpeg) if bm is not None \
            else banco.entrenamiento(rasgo, idx, y, args.jpeg)
        entrenados.append((rasgo, sonda.crear(cab).fit(*datos)))
    Detector.guardar(args.destino, args.nombre, entrenados, cfg["frecuencia"]["lado"], umbral)
    print("Guardado", args.destino)
