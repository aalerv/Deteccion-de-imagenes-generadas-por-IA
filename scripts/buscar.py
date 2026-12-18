"""Busqueda de detectores con validacion anidada sobre la particion train.

Cada prueba queda en resultados/busqueda_validacion.csv. La particion test no se
usa en ninguna de estas ordenes.

Ejemplos:
    python scripts/buscar.py extraer clip_L14 dinov2_L14
    python scripts/buscar.py capas clip_L14
    python scripts/buscar.py probar "clip_L14:c12+clip_L14:c16" --C 0.1 0.3 1
    python scripts/buscar.py probar "clip_L14:c12" --mlp
    python scripts/buscar.py mejores
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import busqueda as B, extractores  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402


def _jpeg(v: str):
    """Calidad JPEG (90) o "fA+B" (falsas comprimidas antes con A, luego todo con B)."""
    return v if v.startswith("f") else int(v)


def banco():
    cfg = cargar_config()
    return B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)


def imprimir(res: dict, config: str, gens):
    vals = " ".join(f"{g[:4]}={res[f'acc_val_{g}']:.3f}" for g in gens)
    print(f"{res['acc']:.4f} f1={res['f1']:.4f} auc={res['auc']:.4f} | {config} | val por gen: {vals}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="orden", required=True)
    a = sub.add_parser("extraer")
    a.add_argument("extractores", nargs="+")
    a.add_argument("--perturbaciones", nargs="*", default=[])
    a.add_argument("--jpeg", type=_jpeg, nargs="+", default=[None], help="recomprime train antes de extraer")
    a.add_argument("--sin_test", action="store_true")
    a = sub.add_parser("capas")
    a.add_argument("extractor")
    a.add_argument("--C", type=float, default=1.0)
    a.add_argument("--jpeg", type=_jpeg, default=None)
    a = sub.add_parser("probar")
    a.add_argument("rasgos", nargs="+", help="cada rasgo es una prueba aparte")
    a.add_argument("--ensemble", action="store_true", help="una sola prueba: media de las probabilidades")
    a.add_argument("--C", type=float, nargs="+", default=[1.0])
    a.add_argument("--mlp", action="store_true")
    a.add_argument("--oculta", type=int, default=512)
    a.add_argument("--wd", type=float, default=1e-2)
    a.add_argument("--epocas", type=int, default=30)
    a.add_argument("--jpeg", type=_jpeg, default=None)
    a.add_argument("--jpeg_eval", type=_jpeg, default=None, help="valida con imagenes recomprimidas")
    a.add_argument("--nota", default="")
    a = sub.add_parser("mejores")
    a.add_argument("-n", type=int, default=25)
    args = ap.parse_args()

    if args.orden == "mejores":
        df = pd.read_csv(B.REGISTRO).sort_values("acc", ascending=False)
        pd.set_option("display.width", 250, "display.max_colwidth", 120)
        print(df[["acc", "f1", "auc", "jpeg_entrenamiento", "config"]].head(args.n).to_string(index=False))
        raise SystemExit

    b = banco()
    if args.orden == "extraer":
        for nombre in args.extractores:
            t0 = time.time()
            for q in args.jpeg:
                extractores.rasgos(b.train, nombre, "original", q)
            if not args.sin_test:
                for p in ["original", *args.perturbaciones]:
                    extractores.rasgos(b.test, nombre, p)
            print(f"{nombre}: extraido en {(time.time() - t0) / 60:.1f} min", flush=True)
        extractores.liberar()

    elif args.orden == "capas":
        capas, _ = extractores.rasgos(b.train, args.extractor, "original", args.jpeg)
        n = capas.shape[1] if capas is not None else 0
        sels = ["final"] + [f"{t}{i}" for i in range(n) for t in ("c", "p")]
        filas = []
        for s in sels:
            r = f"{args.extractor}:{s}"
            res = B.probar(b, [(r, {"tipo": "logistica", "C": args.C})], args.jpeg, nota="barrido de capas")
            imprimir(res, r, b.gens)
            filas.append((res["acc"], r))
            b.olvidar()
        print("\nMejores capas:")
        for acc, r in sorted(filas, reverse=True)[:8]:
            print(f"  {acc:.4f} {r}")

    elif args.orden == "probar":
        for C in args.C:
            if args.mlp:
                cab = {"tipo": "mlp", "oculta": args.oculta, "wd": args.wd, "epocas": args.epocas}
            else:
                cab = {"tipo": "logistica", "C": C}
            grupos = [[(r, cab) for r in args.rasgos]] if args.ensemble else [[(r, cab)] for r in args.rasgos]
            for miembros in grupos:
                res = B.probar(b, miembros, args.jpeg, nota=args.nota, jpeg_eval=args.jpeg_eval)
                imprimir(res, res.get("config", B.nombre_config(miembros)), b.gens)
            if args.mlp:
                break
