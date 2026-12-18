"""Evaluacion en test del detector general (con reales modernas en el entrenamiento).

Como scripts/evaluar_final.py, pero en cada pliegue una fraccion de las reales de
entrenamiento son modernas (Unsplash y COCO, partes de entrenamiento y validacion).
Ademas de Tiny-GenImage test, mide con las reales modernas de la parte de prueba
(2.100, nunca usadas para elegir nada): que fraccion se reconoce como real y la
exactitud 1:1 frente a las falsas de test del generador no visto.

    python scripts/evaluar_general.py --nombre general --config "..." --modernas 0.4 --umbral 0.3
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from detector_ia import busqueda as B, metricas, modernas as M, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice, particiones  # noqa: E402
from evaluar_final import leer_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--modernas", type=float, default=0.4)
    ap.add_argument("--umbral", type=float, required=True)
    ap.add_argument("--protocolos", nargs="+", default=["logo", "sd15"])
    args = ap.parse_args()

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    bm = M.BancoModerno(b)
    miembros = leer_config(args.config)
    perts = cfg["perturbaciones"] + ["doble_jpeg"]
    pos = pd.Series(np.arange(len(b.train)), index=b.train.ruta)
    pool = np.random.default_rng(cfg["semilla"]).permutation(np.r_[bm.mod_ent, bm.mod_val])
    prueba = bm.mod_prueba
    fuentes = bm.mod.fuente.to_numpy()[prueba]
    u = args.umbral
    for prot in args.protocolos:
        t0 = time.time()
        tablas, filas_mod = [], []
        for part in particiones(b.indice, prot, b.gens, cfg["semilla"]):
            idx = pos[part.entrenamiento.ruta].to_numpy()
            gen = b.train.generador.to_numpy()[idx]
            falsas, reales = idx[gen != REAL], idx[gen == REAL]
            k = int(round(args.modernas * len(falsas)))
            mod = pool[:k]
            reales = reales[:len(falsas) - k]
            idx_t = np.r_[reales, falsas]
            y = np.r_[np.zeros(len(reales)), np.ones(len(falsas))].astype(np.float32)
            modelos = [sonda.crear(cab).fit(*bm.entrenamiento(r, idx_t, y, mod, B.MEZCLA)) for r, cab in miembros]
            for pert in perts:
                p = np.mean([m.predict_proba(b.matriz(r, "test", pert)) for m, (r, _) in zip(modelos, miembros)], 0)
                t = metricas.por_generador(b.test, p, part.generadores_vistos, umbral=u)
                t.insert(0, "umbral", u)
                t.insert(0, "perturbacion", pert)
                t.insert(0, "entrenado_con", part.nombre)
                tablas.append(t)
                if pert == "original":
                    pm = np.mean([m.predict_proba(bm.matriz(r)[prueba]) for m, (r, _) in zip(modelos, miembros)], 0)
                    for g in sorted(set(b.test.generador) - {REAL} - set(part.generadores_vistos)):
                        pf = p[(b.test.generador == g).to_numpy()]
                        for fu in ("todas", "unsplash", "coco"):
                            pr = pm if fu == "todas" else pm[fuentes == fu]
                            acc, f1, auc = B._metricas(np.random.default_rng(0).permutation(pr), pf, u)
                            filas_mod.append({"entrenado_con": part.nombre, "generador_prueba": g, "reales": fu,
                                              "acc": acc, "f1": f1, "auc": auc,
                                              "acc_real": float(np.mean(pr < u)), "acc_falsa": float(np.mean(pf >= u)),
                                              "n_real": len(pr)})
        t = pd.concat(tablas, ignore_index=True)
        t.insert(0, "homogeneizar_jpeg", False)
        t.insert(0, "protocolo", prot)
        t.insert(0, "metodo", args.nombre)
        t.round(4).to_csv(RAIZ / "resultados" / f"{args.nombre}_{prot}.csv", index=False)
        tm = pd.DataFrame(filas_mod)
        tm.insert(0, "protocolo", prot)
        tm.round(4).to_csv(RAIZ / "resultados" / f"{args.nombre}_{prot}_reales_modernas.csv", index=False)
        nv = t[(t.perturbacion == "original") & ~t.visto]
        print(f"{prot}: no vistos (reales ImageNet) acc {nv.acc.mean():.4f} F1 {nv.f1.mean():.4f} AUC {nv.auc.mean():.4f}"
              f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
        for fu in ("todas", "unsplash", "coco"):
            s = tm[tm.reales == fu]
            print(f"    reales modernas de prueba ({fu}): acc 1:1 {s.acc.mean():.4f}, reales bien {s.acc_real.mean():.4f}")
        for pert in perts:
            print(f"    {pert}: {t[(t.perturbacion == pert) & ~t.visto].acc.mean():.4f}")
    (RAIZ / "resultados" / f"{args.nombre}_eleccion.json").write_text(json.dumps(
        {"global": B.nombre_config(miembros), "modernas": args.modernas, "umbral": u}, indent=2), encoding="utf-8")
