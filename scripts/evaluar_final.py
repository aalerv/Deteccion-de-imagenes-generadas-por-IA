"""Evalua en test, una sola vez, los detectores elegidos en la validacion.

Eleccion anidada: en cada pliegue "sin_X" del protocolo logo se usa la
configuracion con mejor exactitud de validacion en ese pliegue (columna
acc_sin_X de resultados/busqueda_validacion.csv), que nunca vio X. Para el
protocolo sd15 y para el modelo de la app se usa la mejor por exactitud global.

Ejemplos:
    python scripts/evaluar_final.py --nombre sonda_capas --anidado
    python scripts/evaluar_final.py --nombre sonda_capas --anidado --filtro "clip_L14:"
    python scripts/evaluar_final.py --nombre clip_c16 --config "clip_L14:c16 [{\\"C\\": 1.0, \\"tipo\\": \\"logistica\\"}]"
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import busqueda as B  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402


def leer_config(texto: str) -> list[tuple[str, dict]]:
    miembros = []
    for parte in texto.split(" || "):
        m = re.fullmatch(r"(.+?) \[(\{.*\})\]", parte.strip())
        miembros.append((m.group(1), json.loads(m.group(2))))
    return miembros


UMBRALES = [round(0.1 + 0.05 * i, 2) for i in range(11)]  # 0,10 a 0,60


def umbral_validado(banco, miembros, jpeg, columna: str) -> tuple[float, float]:
    """Umbral con mejor exactitud de validacion (media de doble JPEG y originales)."""
    puntos = [banco.validar(miembros, jpeg, ev, umbrales=UMBRALES) for ev in (None, 0)]
    medias = {u: sum(p[u][columna] for p in puntos) / len(puntos) for u in UMBRALES}
    u = max(medias, key=medias.get)
    return u, float(medias[u])


def candidatos(filtro: str | None, jpeg, criterio: str = "ambas") -> pd.DataFrame:
    """Configuraciones candidatas con sus puntuaciones de validacion.

    criterio "doble": solo la validacion con doble JPEG.
    criterio "ambas": media de esa validacion y de la validacion con los archivos
    originales (fila "@validado_jpeg0"); solo entran las que tienen las dos.
    """
    df = pd.read_csv(B.REGISTRO)
    df = df[df.jpeg_entrenamiento.fillna(0).astype(str) == str(jpeg)].drop_duplicates("config", keep="last")
    orig = df[df.config.str.endswith(" @validado_jpeg0")].copy()
    orig["config"] = orig.config.str.replace(" @validado_jpeg0", "", regex=False)
    df = df[~df.config.str.contains("@validado|afinado")]  # diagnosticos y pilotos, no candidatos
    if filtro:
        df = df[df.config.str.contains(filtro, regex=True)]
    if criterio == "ambas":
        cols = ["acc", "f1", "auc"] + [c for c in df.columns if c.startswith("acc_sin_") or c.startswith("acc_val_")]
        o = orig.set_index("config")[cols]
        df = df[df.config.isin(o.index)].copy()
        for c in cols:
            df[c] = (df[c].to_numpy() + o.loc[df.config, c].to_numpy()) / 2
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nombre", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--config")
    g.add_argument("--anidado", action="store_true")
    ap.add_argument("--filtro", default=None, help="expresion regular sobre las configuraciones candidatas")
    ap.add_argument("--jpeg", default=B.MEZCLA,
                    help="recompresion de los rasgos de train (0 = originales, fi+90, 0|fi+90 = mezcla...)")
    ap.add_argument("--protocolos", nargs="+", default=["logo", "sd15"])
    ap.add_argument("--criterio", choices=["ambas", "doble"], default="ambas")
    ap.add_argument("--umbral", default="0.5",
                    help="umbral de decision, o 'validado' para elegirlo en la validacion de cada pliegue")
    args = ap.parse_args()

    cfg = cargar_config()
    banco = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    perts = cfg["perturbaciones"] + ["doble_jpeg"]
    jpeg = None if args.jpeg in ("0", 0, None) else (int(args.jpeg) if str(args.jpeg).isdigit() else args.jpeg)
    eleccion = {}
    if args.anidado:
        c = candidatos(args.filtro, args.jpeg, args.criterio)
        por_pliegue = {f"sin_{x}": leer_config(c.loc[c[f"acc_sin_{x}"].idxmax(), "config"])
                       for x in banco.gens}
        global_ = leer_config(c.loc[c.acc.idxmax(), "config"])
        eleccion = {k: B.nombre_config(v) for k, v in por_pliegue.items()}
        eleccion["global"] = B.nombre_config(global_)
        print(f"{len(c)} configuraciones candidatas")
    else:
        por_pliegue = None
        global_ = leer_config(args.config)
        eleccion["global"] = B.nombre_config(global_)
    for k, v in eleccion.items():
        print(f"  {k}: {v}")

    umbral_pliegue, umbral_global = {}, 0.5
    if args.umbral == "validado":
        configs = por_pliegue or {f"sin_{x}": global_ for x in banco.gens}
        for k, mbs in configs.items():
            umbral_pliegue[k], acc = umbral_validado(banco, mbs, jpeg, f"acc_{k}")
            print(f"  umbral {k}: {umbral_pliegue[k]} (validacion {acc:.4f})")
        umbral_global, acc = umbral_validado(banco, global_, jpeg, "acc")
        print(f"  umbral global: {umbral_global} (validacion {acc:.4f})")
        eleccion["umbrales"] = {**umbral_pliegue, "global": umbral_global}
    else:
        umbral_global = float(args.umbral)

    tablas = []
    for prot in args.protocolos:
        t0 = time.time()
        u = umbral_pliegue if (prot == "logo" and umbral_pliegue) else umbral_global
        t = banco.evaluar_test(global_, prot, perts, jpeg,
                               por_pliegue=por_pliegue if prot == "logo" else None, umbral=u)
        # con mezcla el entrenamiento incluye los archivos tal cual: no es homogeneizado
        t.insert(0, "homogeneizar_jpeg", bool(jpeg) and "|" not in str(jpeg))
        t.insert(0, "protocolo", prot)
        t.insert(0, "metodo", args.nombre)
        destino = RAIZ / "resultados" / f"{args.nombre}_{prot}.csv"
        t.round(4).to_csv(destino, index=False)
        nv = t[(t.perturbacion == "original") & ~t.visto]
        print(f"{prot}: exactitud no vistos {nv.acc.mean():.4f} | F1 {nv.f1.mean():.4f} | "
              f"AUC {nv.auc.mean():.4f} ({(time.time() - t0) / 60:.1f} min) -> {destino.name}")
        if prot == "logo":
            for _, f in nv.iterrows():
                print(f"    {f.entrenado_con}: {f.acc:.4f}")
    (RAIZ / "resultados" / f"{args.nombre}_eleccion.json").write_text(
        json.dumps(eleccion, indent=2, ensure_ascii=False), encoding="utf-8")
