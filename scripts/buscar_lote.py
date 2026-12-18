"""Valida una lista de configuraciones con el criterio final y tambien con los
archivos originales (reales JPEG, falsas PNG), para elegir por la media de las dos.

    python scripts/buscar_lote.py                 # entrenamiento con doble JPEG
    python scripts/buscar_lote.py --mezcla        # originales y doble JPEG a la vez
"""
import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import busqueda as B  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402


def L(C):
    return {"C": C, "tipo": "logistica"}


CONFIGS = (
    [[(f"clip_L14:{t}{i}", L(0.001))] for i in range(8, 21) for t in ("c", "p")]
    + [[("clip_L14:c13", L(C))] for C in (0.0003, 0.003, 0.01)]
    + [[(r, L(C))] for r in ("clip_L14:cp13", "clip_L14:c10-16m", "clip_L14:c12-14m", "clip_L14:cp12-14m")
       for C in (0.0003, 0.001)]
    + [[("clip_L14:final", L(C))] for C in (0.01, 1.0)]
    + [[("clip_L14_recorte:cp13-23m", L(C))] for C in (0.0001, 0.0003, 0.001, 0.003)]
    + [[("clip_L14_recorte:c17", L(0.01))], [("clip_L14_recorte:c13", L(0.01))]]
    + [[("clip_L14:c13", L(a)), ("clip_L14_recorte:cp13-23m", L(b))]
       for a in (0.0003, 0.001) for b in (0.0001, 0.0003, 0.001)]
    + [[("clip_L14:c13+clip_L14_recorte:cp13-23m", L(C))] for C in (0.0003, 0.001)]
)

# con mezcla: las capas que mejor resistian cada condicion por separado y sus combinaciones
CONFIGS_MEZCLA = (
    [[(f"clip_L14:{r}", L(C))] for r in ("c13", "c16", "c20", "p15", "cp13", "c12-14m", "c13-20m", "final")
     for C in (0.0003, 0.001, 0.003)]
    + [[("clip_L14_recorte:cp13-23m", L(C))] for C in (0.0001, 0.0003, 0.001)]
    + [[("clip_L14_recorte:c16", L(C))] for C in (0.001, 0.01)]
    + [[("clip_L14:c13", L(a)), ("clip_L14_recorte:cp13-23m", L(b))]
       for a in (0.0003, 0.001) for b in (0.0001, 0.0003)]
    + [[("clip_L14:c16", L(0.001)), ("clip_L14_recorte:cp13-23m", L(0.0003))]]
    + [[("clip_L14:c20", L(0.001)), ("clip_L14_recorte:cp13-23m", L(0.0003))]]
    + [[("clip_L14:c13", L(0.001)), ("clip_L14:c20", L(0.001)), ("clip_L14_recorte:cp13-23m", L(0.0003))]]
)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mezcla", action="store_true")
    args = ap.parse_args()
    jpeg = B.MEZCLA if args.mezcla else B.JPEG_DOBLE
    configs = CONFIGS_MEZCLA if args.mezcla else CONFIGS
    cfg = cargar_config()
    banco = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    for miembros in configs:
        nota = f"entrenado con {jpeg}"
        r1 = B.probar(banco, miembros, jpeg, nota=nota + ", validado con doble JPEG")
        r2 = B.probar(banco, miembros, jpeg, nota=nota + ", validado con originales", jpeg_eval=0)
        print(f"{(r1['acc'] + r2['acc']) / 2:.4f} doble={r1['acc']:.4f} original={r2['acc']:.4f} | "
              f"{B.nombre_config(miembros)}", flush=True)
