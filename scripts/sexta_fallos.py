"""Analisis de fallos en la prueba de 1.898 (pruebas_web_2000) de los dos modelos:
acierto por tipo, generador/fuente y tamano, en original e igualada."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

SAL = Path("pruebas_web_2000")
UMBRAL = {"actual": 0.58, "sexta": 0.62}


def main():
    o = pd.read_csv(SAL / "origen.csv")
    o = o[o.elegida == True].copy()  # noqa: E712
    o["grupo"] = np.where(o.clase == "ia", o.generador.fillna(o.fuente), o.fuente)
    lado = o[["ancho", "alto"]].max(axis=1)
    o["tamano"] = pd.cut(lado, [0, 768, 1280, 2048, 1e9], labels=["<=768", "769-1280", "1281-2048", ">2048"])
    filas = []
    for modelo, u in UMBRAL.items():
        for cond in ["original", "igualada"]:
            p = pd.read_csv(SAL / f"pred_{modelo}_{cond}.csv")[["archivo", "puntuacion", "veredicto"]]
            d = o.merge(p, on="archivo")
            d["bien"] = (d.puntuacion >= u) == (d.clase == "ia")
            d["dudosa"] = d.veredicto == "dudosa"
            for por in ["tipo", "grupo", "tamano"]:
                g = d.groupby(["clase", por], observed=True).agg(n=("bien", "size"), bien=("bien", "mean"), dudosa=("dudosa", "mean")).reset_index()
                g = g.rename(columns={por: "valor"})
                g["por"], g["modelo"], g["cond"] = por, modelo, cond
                filas.append(g)
    t = pd.concat(filas)
    t.to_csv("resultados/sexta/fallos_prueba_1898.csv", index=False)
    pd.set_option("display.width", 200)
    for por in ["tipo", "grupo", "tamano"]:
        v = t[t.por == por].pivot_table(index=["clase", "valor"], columns=["cond", "modelo"], values="bien").round(3)
        n = t[(t.por == por) & (t.modelo == "actual") & (t.cond == "original")].set_index(["clase", "valor"]).n
        v["n"] = n
        print(f"\n== acierto por {por}\n", v)


if __name__ == "__main__":
    main()
