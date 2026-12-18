"""Afinado parcial de una red preentrenada.

Modo piloto (solo train): entrena sin los generadores de un par y valida con
ellos frente a las reales de validacion, igual que la validacion anidada.
Modo final: protocolo logo o sd15 sobre test, una vez elegida la configuracion.

    python scripts/afinar.py piloto --extractor clip_L14 --bloques 4 --pares Midjourney,VQDM
    python scripts/afinar.py final --extractor clip_L14 --bloques 4 --nombre clip_afinado
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import afinado, busqueda as B, metricas  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice, particiones  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["piloto", "final"])
    ap.add_argument("--extractor", default="clip_L14")
    ap.add_argument("--bloques", type=int, default=4)
    ap.add_argument("--epocas", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--p_jpeg", type=float, default=1.0)
    ap.add_argument("--p_desenfoque", type=float, default=0.2)
    ap.add_argument("--imagenes_por_epoca", type=int, default=None)
    ap.add_argument("--volteo", action="store_true", help="media con la imagen volteada al predecir")
    ap.add_argument("--pares", nargs="+", default=["Midjourney,ADM"])
    ap.add_argument("--eval_jpeg", default="f95+90", help="recompresion de las imagenes de validacion del piloto")
    ap.add_argument("--nombre", default="clip_afinado")
    ap.add_argument("--protocolos", nargs="+", default=["logo"])
    ap.add_argument("--pliegues", nargs="*", default=None, help="solo estos pliegues del protocolo logo")
    args = ap.parse_args()

    cfg = cargar_config()
    indice = cargar_indice(cfg["datos"]["indice"])
    banco = B.Banco(indice, cfg)
    hp = dict(extractor=args.extractor, bloques=args.bloques, epocas=args.epocas, lr=args.lr,
              lote=args.lote, p_jpeg=args.p_jpeg, p_desenfoque=args.p_desenfoque,
              imagenes_por_epoca=args.imagenes_por_epoca)
    print(json.dumps(hp), flush=True)

    if args.modo == "piloto":
        tr = banco.train
        for par in args.pares:
            a, b = par.split(",")
            t0 = time.time()
            ajuste = [g for g in banco.gens if g not in (a, b)]
            falsas = np.concatenate([banco.idx_gen[g] for g in ajuste])
            idx = np.r_[banco.reales_ent[:len(falsas)], falsas]
            m = afinado.entrenar(tr.iloc[idx], semilla=cfg["semilla"], **hp)
            ev = np.r_[banco.reales_val, banco.idx_gen[a], banco.idx_gen[b]]
            p = afinado.predecir(m, tr.ruta.iloc[ev], volteo=args.volteo, jpeg_previo=args.eval_jpeg)
            nr = len(banco.reales_val)
            pr, pa, pb = p[:nr], p[nr:nr + len(banco.idx_gen[a])], p[nr + len(banco.idx_gen[a]):]
            ra, rb = B._metricas(pr, pa), B._metricas(pr, pb)
            print(f"par {par}: {a} acc={ra[0]:.4f} f1={ra[1]:.4f} auc={ra[2]:.4f} | "
                  f"{b} acc={rb[0]:.4f} f1={rb[1]:.4f} auc={rb[2]:.4f} | "
                  f"acc reales={np.mean(pr < .5):.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
            fila = {"acc": (ra[0] + rb[0]) / 2, "f1": (ra[1] + rb[1]) / 2, "auc": (ra[2] + rb[2]) / 2,
                    f"acc_val_{a}": ra[0], f"acc_val_{b}": rb[0]}
            B.registrar(f"afinado {json.dumps(hp, sort_keys=True)}{' volteo' if args.volteo else ''}",
                        args.eval_jpeg, fila, time.time() - t0,
                        nota=f"piloto afinado, par {par}, validado con jpeg {args.eval_jpeg}")
            del m
            torch.cuda.empty_cache()
    else:
        perts = cfg["perturbaciones"]
        for prot in args.protocolos:
            tablas = []
            for part in particiones(indice, prot, banco.gens, cfg["semilla"]):
                if args.pliegues and part.nombre not in args.pliegues:
                    continue
                t0 = time.time()
                m = afinado.entrenar(part.entrenamiento, semilla=cfg["semilla"], **hp)
                for pert in perts:
                    p = afinado.predecir(m, part.prueba.ruta, pert, volteo=args.volteo)
                    t = metricas.por_generador(part.prueba, p, part.generadores_vistos)
                    t.insert(0, "perturbacion", pert)
                    t.insert(0, "entrenado_con", part.nombre)
                    tablas.append(t)
                    if pert == "original":
                        nv = t[~t.visto]
                        print(f"  {part.nombre}: no vistos exactitud {nv.acc.mean():.4f} | F1 "
                              f"{nv.f1.mean():.4f} | AUC {nv.auc.mean():.4f} "
                              f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                del m
                torch.cuda.empty_cache()
                res = pd.concat(tablas, ignore_index=True)
                res.insert(0, "homogeneizar_jpeg", False)
                res.insert(0, "protocolo", prot)
                res.insert(0, "metodo", args.nombre)
                # se guarda tras cada pliegue para no perder trabajo si algo se corta
                res.round(4).to_csv(RAIZ / "resultados" / f"{args.nombre}_{prot}.csv", index=False)
