"""Evaluacion unica en test del detector con datos ampliados (tercera version).

Dos partes, con la configuracion, el umbral y la franja dudosa elegidos en validacion:

1. Tiny-GenImage, dejando fuera un generador (logo): en cada pliegue se entrena con los
   otros seis, las falsas recientes (entrenamiento y validacion) y las reales de
   entrenamiento y validacion; se mide frente al generador no visto con las reales de
   test de ImageNet, en original, JPEG 90/75/50, mitad, doble JPEG y cadena web (web1).

2. El modelo de la app (los siete generadores) frente a lo que nunca se uso:
   - reales de prueba: Unsplash/COCO, Open Images y Unsplash nuevas;
   - falsas recientes de prueba de familias vistas y de las familias reservadas solo para
     la prueba (Grok, Seedream, Reve, Hunyuan);
   en archivo original (las falsas, con doble JPEG: casi todas llegan en WEBP) y con la cadena web.

Exactitud por separado en reales y en falsas, exactitud 1:1, F1 y AUC.

    python scripts/evaluar_ampliado.py --config "..." --umbral 0.3 --franja 0.2 0.45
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

from detector_ia import ampliado as A, busqueda as B, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402
from evaluar_final import leer_config  # noqa: E402

PERTS = ["original", "jpeg90", "jpeg75", "jpeg50", "mitad", "doble_jpeg", "web1"]


def metricas(pr, pf, u, franja=None):
    acc, f1, auc = B._metricas(pr, pf, u)
    r = {"acc_1a1": acc, "f1": f1, "auc": auc, "reales_bien": float(np.mean(pr < u)),
         "falsas_bien": float(np.mean(pf >= u)), "n_reales": len(pr), "n_falsas": len(pf)}
    if franja:
        lo, hi = franja
        dr, df_ = (pr >= lo) & (pr < hi), (pf >= lo) & (pf < hi)
        r["dudosas"] = float(0.5 * dr.mean() + 0.5 * df_.mean())
        r["reales_bien_fuera"] = float((pr[~dr] < lo).mean()) if (~dr).any() else float("nan")
        r["falsas_bien_fuera"] = float((pf[~df_] >= hi).mean()) if (~df_).any() else float("nan")
    return r


def entrenar(ba, miembros, gen_fuera, frac_mod, frac_oi, semilla):
    b = ba.b
    rng = np.random.default_rng(semilla)
    gen = b.train.generador.to_numpy()
    falsas = np.flatnonzero((gen != REAL) & (gen != gen_fuera))
    reales = rng.permutation(np.flatnonzero(gen == REAL))
    nf = np.r_[ba.nf_ent, ba.nf_val_vistas, ba.nf_val_nuevas]
    mod = rng.permutation(np.r_[ba.bm.mod_ent, ba.bm.mod_val])
    oi = rng.permutation(np.r_[ba.oi_ent, ba.oi_val])
    k_in, k_mod, k_oi = A.reparto_reales(len(falsas) + len(nf), frac_mod, frac_oi, len(reales), len(mod), len(oi))
    modelos = []
    for r, cab in miembros:
        X, y = A.datos_entrenamiento(ba, r, A.CONDS, reales[:k_in], falsas, mod[:k_mod], oi[:k_oi], nf)
        modelos.append(sonda.crear(cab).fit(X, y))
        del X
    return modelos


def predecir(modelos, miembros, matriz):
    return np.mean([m.predict_proba(matriz(r)) for m, (r, _) in zip(modelos, miembros)], 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="ampliado")
    ap.add_argument("--config", required=True)
    ap.add_argument("--umbral", type=float, required=True)
    ap.add_argument("--franja", type=float, nargs=2, default=None)
    ap.add_argument("--frac-mod", type=float, default=0.25)
    ap.add_argument("--frac-oi", type=float, default=0.25)
    args = ap.parse_args()
    u, fr = args.umbral, args.franja

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    miembros = leer_config(args.config)
    te = b.test
    gen_te = te.generador.to_numpy()
    filas = []

    # 1. logo en Tiny-GenImage
    t0 = time.time()
    for g in b.gens:
        modelos = entrenar(ba, miembros, g, args.frac_mod, args.frac_oi, cfg["semilla"])
        for pert in PERTS:
            p = predecir(modelos, miembros, lambda r: b.matriz(r, "test", pert))
            filas.append({"parte": "tiny_logo", "generador": g, "condicion": pert,
                          **metricas(p[gen_te == REAL], p[gen_te == g], u, fr)})
        print(f"logo {g}: original {filas[-7]['acc_1a1']:.4f} web1 {filas[-1]['acc_1a1']:.4f} "
              f"({(time.time() - t0) / 60:.1f} min)", flush=True)

    # 2. modelo de la app frente a reales y falsas recientes de prueba
    modelos = entrenar(ba, miembros, None, args.frac_mod, args.frac_oi, cfg["semilla"])
    nf = ba.df["nf"]
    nf_pr = np.flatnonzero(nf.parte.to_numpy() == "prueba")
    reservadas = nf.familia.isin(A.FAMILIAS_PRUEBA).to_numpy()[nf_pr]
    mod_pr = ba.bm.mod_prueba
    oi_pr = np.flatnonzero(ba.df["oi"].parte.to_numpy() == "prueba")
    for cond, c_real, c_falsa in (("original", "0", "fi+90"), ("web1", "web1@0", "web1@0")):
        pm = predecir(modelos, miembros, lambda r: ba.matriz(r, "mod", c_real)[mod_pr])
        po = predecir(modelos, miembros, lambda r: ba.matriz(r, "oi", c_real)[oi_pr])
        pf = predecir(modelos, miembros, lambda r: ba.matriz(r, "nf", c_falsa)[nf_pr])
        fu_m = ba.bm.mod.fuente.to_numpy()[mod_pr]
        fu_o = ba.df["oi"].fuente.to_numpy()[oi_pr]
        reales = {"todas": np.r_[pm, po], "unsplash": np.r_[pm[fu_m == "unsplash"], po[fu_o == "unsplash"]],
                  "coco": pm[fu_m == "coco"], "openimages": po[fu_o == "openimages"]}
        falsas = {"todas": pf, "familias_vistas": pf[~reservadas], "familias_reservadas": pf[reservadas]}
        fam = nf.familia.to_numpy()[nf_pr]
        for f in sorted(set(fam)):
            falsas[f"familia_{f}"] = pf[fam == f]
        rng = np.random.default_rng(0)
        for nr_, pr in reales.items():
            for nf_, pff in falsas.items():
                if nr_ != "todas" and nf_ != "todas":
                    continue
                filas.append({"parte": "app_recientes", "reales": nr_, "falsas": nf_, "condicion": cond,
                              **metricas(rng.permutation(pr), pff, u, fr)})
        print(f"app {cond}: reales bien {np.mean(reales['todas'] < u):.4f}, falsas vistas {np.mean(falsas['familias_vistas'] >= u):.4f}, "
              f"reservadas {np.mean(falsas['familias_reservadas'] >= u):.4f}", flush=True)

    t = pd.DataFrame(filas)
    t.round(4).to_csv(RAIZ / "resultados" / f"{args.nombre}_test.csv", index=False)
    lo = t[t.parte == "tiny_logo"].groupby("condicion")[["acc_1a1", "reales_bien", "falsas_bien", "f1", "auc"]].mean()
    print(lo.round(4).to_string())
    (RAIZ / "resultados" / f"{args.nombre}_eleccion.json").write_text(json.dumps(
        {"config": args.config, "umbral": u, "franja": fr, "frac_mod": args.frac_mod, "frac_oi": args.frac_oi},
        indent=2), encoding="utf-8")
