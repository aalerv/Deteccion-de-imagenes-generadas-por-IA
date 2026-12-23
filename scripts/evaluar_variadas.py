"""Evaluacion unica en test de la cuarta ronda (reales variadas), con lo elegido en validacion.

Entrena el modelo de la app con la configuracion elegida (Tiny-GenImage completo, falsas recientes de
entrenamiento y validacion, reales de entrenamiento y validacion, reales variadas de WIT y Rico) y lo
compara con los modelos guardados (el actual, modelos/detector.pt, y el general, modelos/detector_general.pt)
en lo que ninguno ha visto:
  - reales del Met Museum (fuente reservada solo para la prueba);
  - reales de prueba de Unsplash, COCO y Open Images;
  - falsas recientes de prueba (familias vistas y las cuatro reservadas: Grok, Seedream, Reve, Hunyuan);
en archivo original (falsas con doble JPEG: casi todas llegan en WEBP) y con la cadena web.

Cada modelo con su umbral y su franja dudosa. Guarda el modelo nuevo en --destino (no lo instala).

    python scripts/evaluar_variadas.py --config "..." --umbral 0.4 --franja 0.25 0.6 --frac-var 0.2 ...
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from detector_ia import ampliado as A, busqueda as B, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import Detector, _Cabeza  # noqa: E402
from evaluar_ampliado import metricas  # noqa: E402
from evaluar_final import leer_config  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", default="variadas")
    ap.add_argument("--config", required=True)
    ap.add_argument("--umbral", type=float, required=True)
    ap.add_argument("--franja", type=float, nargs=2, required=True)
    ap.add_argument("--platt", type=float, nargs=2, required=True)
    ap.add_argument("--frac-mod", type=float, required=True)
    ap.add_argument("--frac-oi", type=float, required=True)
    ap.add_argument("--frac-var", type=float, required=True)
    ap.add_argument("--destino", default=str(RAIZ / "modelos" / "detector_variadas.pt"))
    args = ap.parse_args()

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    miembros = leer_config(args.config)

    # modelo nuevo, como el de la app
    rng = np.random.default_rng(cfg["semilla"])
    gen = b.train.generador.to_numpy()
    falsas = np.flatnonzero(gen != REAL)
    reales = rng.permutation(np.flatnonzero(gen == REAL))
    nf = np.r_[ba.nf_ent, ba.nf_val_vistas, ba.nf_val_nuevas]
    mod = rng.permutation(np.r_[ba.bm.mod_ent, ba.bm.mod_val])
    oi = rng.permutation(np.r_[ba.oi_ent, ba.oi_val])
    var = ba.var_ent
    k = A.reparto_reales(len(falsas) + len(nf), args.frac_mod, args.frac_oi, len(reales), len(mod), len(oi),
                         args.frac_var, len(var))
    k_in, k_mod, k_oi = k[:3]
    k_var = k[3] if len(k) > 3 else 0
    print(f"Falsas {len(falsas)} + {len(nf)}; reales {k_in} ImageNet, {k_mod} Unsplash/COCO, {k_oi} Open Images, {k_var} variadas", flush=True)
    entrenados = []
    for r, cab in miembros:
        X, y = A.datos_entrenamiento(ba, r, A.CONDS, reales[:k_in], falsas, mod[:k_mod], oi[:k_oi], nf, var[:k_var])
        entrenados.append((r, sonda.crear(cab).fit(X, y)))
        del X
        print("entrenado", r, flush=True)
    Detector.guardar(args.destino, "ensemble CLIP ViT-L/14 (reales variadas, datos ampliados y cadena web)",
                     entrenados, cfg["frecuencia"]["lado"], args.umbral,
                     calibracion={"a": args.platt[0], "b": args.platt[1]}, franja=tuple(args.franja))

    # los tres modelos sobre los mismos rasgos en cache (solo las cabezas: sin cargar las redes en la GPU)
    class _Ligero:
        def __init__(self, ruta):
            paq = torch.load(ruta, map_location="cpu", weights_only=False)
            self.miembros, self.umbral = paq["miembros"], float(paq["umbral"])
            self.franja = tuple(paq["franja"]) if paq.get("franja") else None
            self.disp = sonda.DISP
            self.cabezas = [_Cabeza(e, self.disp) for _, e in self.miembros]

    modelos = {"nuevo": _Ligero(args.destino), "actual": _Ligero(RAIZ / "modelos" / "detector.pt"),
               "general": _Ligero(RAIZ / "modelos" / "detector_general.pt")}

    def prob(det, grupo, cond, filas=None):
        ps = []
        for (rasgo, e), cab in zip(det.miembros, det.cabezas):
            X = ba.matriz(rasgo, grupo, cond)
            X = X if filas is None else X[filas]
            ps.append(cab(torch.as_tensor(X, device=det.disp)).cpu().numpy())
        return np.mean(ps, 0)

    nfd = ba.df["nf"]
    nf_pr = np.flatnonzero(nfd.parte.to_numpy() == "prueba")
    reservadas = nfd.familia.isin(A.FAMILIAS_PRUEBA).to_numpy()[nf_pr]
    mod_pr = ba.bm.mod_prueba
    oi_pr = np.flatnonzero(ba.df["oi"].parte.to_numpy() == "prueba")
    filas = []
    for cond, c_real, c_falsa in (("original", "0", "fi+90"), ("web1", "web1@0", "web1@0")):
        for nombre, det in modelos.items():
            u, fr = det.umbral, det.franja
            pm, po = prob(det, "mod", c_real, mod_pr), prob(det, "oi", c_real, oi_pr)
            pmet = prob(det, "rt", c_real)
            pf = prob(det, "nf", c_falsa, nf_pr)
            fu_m = ba.bm.mod.fuente.to_numpy()[mod_pr]
            fu_o = ba.df["oi"].fuente.to_numpy()[oi_pr]
            reales_ = {"met": pmet, "actuales": np.r_[pm, po], "unsplash": np.r_[pm[fu_m == "unsplash"], po[fu_o == "unsplash"]],
                       "coco": pm[fu_m == "coco"], "openimages": po[fu_o == "openimages"]}
            falsas_ = {"todas": pf, "familias_vistas": pf[~reservadas], "familias_reservadas": pf[reservadas]}
            for nr_, pr in reales_.items():
                for nf_, pff in falsas_.items():
                    if nr_ not in ("met", "actuales") and nf_ != "todas":
                        continue
                    filas.append({"modelo": nombre, "condicion": cond, "reales": nr_, "falsas": nf_,
                                  "umbral": u, **metricas(pr, pff, u, fr)})
            print(f"{cond} {nombre}: Met bien {np.mean(pmet < u):.4f}, actuales bien {np.mean(np.r_[pm, po] < u):.4f}, "
                  f"falsas bien {np.mean(pf >= u):.4f}", flush=True)
    t = pd.DataFrame(filas)
    t.round(4).to_csv(RAIZ / "resultados" / f"{args.nombre}_test.csv", index=False)
    (RAIZ / "resultados" / f"{args.nombre}_eleccion.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    print(t[t.falsas == "todas"][["modelo", "condicion", "reales", "acc_1a1", "reales_bien", "falsas_bien", "dudosas"]]
          .round(4).to_string(index=False))
