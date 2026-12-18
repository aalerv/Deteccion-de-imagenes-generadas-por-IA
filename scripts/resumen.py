"""Junta los CSV de resultados/ en tablas Markdown (resultados/resumen.md)."""
import re
import sys
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
DIR = Path(sys.argv[1]) if len(sys.argv) > 1 else RAIZ / "resultados"
METRICAS = [("acc", "Exactitud"), ("f1", "F1"), ("auc", "AUC")]


def tabla_md(df: pd.DataFrame) -> str:
    return df.reset_index().to_markdown(index=False, floatfmt=".3f")


if __name__ == "__main__":
    archivos = sorted(a for a in DIR.glob("*.csv") if re.search(r"_(sd15|logo)(_hjpeg)?$", a.stem))
    if not archivos:
        raise SystemExit("No hay resultados todavia.")
    r = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    r["modelo"] = r.metodo + r.homogeneizar_jpeg.map({True: " (JPEG homog.)", False: ""})
    o = r[r.perturbacion == "original"]
    partes = ["# Resumen de resultados\n", "Generado por `scripts/resumen.py`.\n",
              "Entrenamiento y prueba estan equilibrados 1:1 (tantas reales como falsas, "
              "reales submuestreadas con semilla fija) y el umbral es 0,5. El F1 toma la "
              "clase falsa como positiva.\n"]

    partes.append("## Generadores vistos frente a no vistos (sin perturbar)\n")
    t = o.groupby(["modelo", "protocolo", "visto"])[["acc", "f1", "auc"]].mean().unstack("visto")
    t = t[[(m, v) for m, _ in METRICAS for v in (True, False) if (m, v) in t.columns]]
    nombres = dict(METRICAS)
    t.columns = [f"{nombres[m]} {'vistos' if v else 'no vistos'}" for m, v in t.columns]
    partes.append(tabla_md(t) + "\n")

    for prot, titulo in [("sd15", "Referencia: entrenado solo con SD1.5"),
                         ("logo", "Dejar un generador fuera: generador excluido")]:
        s = o[(o.protocolo == prot) & ((prot == "sd15") | ~o.visto)]
        if not len(s):
            continue
        partes.append(f"## {titulo}\n")
        for m, nombre in METRICAS:
            tabla = s.pivot_table(index="modelo", columns="generador_prueba", values=m)
            tabla["media"] = tabla.mean(axis=1)
            partes.append(f"{nombre}:\n")
            partes.append(tabla_md(tabla) + "\n")

    s = r[(r.protocolo == "logo") & ~r.visto]
    if len(s):
        partes.append("## Robustez: media en el generador excluido segun la perturbacion\n")
        for m, nombre in METRICAS:
            partes.append(f"{nombre}:\n")
            partes.append(tabla_md(s.pivot_table(index="modelo", columns="perturbacion",
                                                 values=m)) + "\n")
    (DIR / "resumen.md").write_text("\n".join(partes), encoding="utf-8")
    print("\n".join(partes))
