"""Sexta ronda: el modelo nuevo (modelos/detector_sexta.pt) en los test anteriores, una sola vez.

- test anterior: reales del Met y actuales (Unsplash/COCO/Open Images) frente a falsas recientes de prueba;
- test nuevo: Flickr30k y WikiArt frente a Kandinsky 2.2 y 3, Wuerstchen y Kolors;
en original (falsas con doble JPEG) y con la cadena web, con las mismas funciones que scripts/evaluar_f1.py.
El modelo actual ya se midio en la ronda F1 (resultados/f1_test.csv, modelo "nuevo" = el de la app).

    python scripts/sexta_tests_anteriores.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import f1_validacion as FV  # noqa: E402
import piloto_lora_web as PL  # noqa: E402
from evaluar_f1 import CONDS, metricas  # noqa: E402
from detector_ia import ampliado as A, busqueda as B, extractores as E, lora  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import _Cabeza  # noqa: E402

if __name__ == "__main__":
    ruta = RAIZ / "modelos" / "detector_sexta.pt"
    paq = torch.load(ruta, map_location="cpu", weights_only=False)
    miembros, umbral, fr = paq["miembros"], float(paq["umbral"]), tuple(paq["franja"])
    cabezas = [_Cabeza(e, "cpu") for _, e in miembros]
    L = paq["lora"]
    m_lora = lora.ClipLoRA(capa=L["args"]["capa"], desde=L["args"]["desde"], rango=L["args"]["rango"])
    m_lora.load_state_dict(L["estado"], strict=False)
    m_lora = m_lora.to(lora.DISP).eval()

    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    tn = pd.read_csv(RAIZ / "data" / "test_nuevo" / "indice.csv")
    dup = pd.read_csv(RAIZ / "data" / "test_nuevo" / "duplicados.csv")
    tn = tn[~tn.ruta.isin(dup.ruta[dup.duplicada])].reset_index(drop=True)
    tn["ruta"] = [str(RAIZ / "data" / "test_nuevo" / r) for r in tn.ruta]
    nfd, oi = ba.df["nf"], ba.df["oi"]
    nf_pr = np.flatnonzero(nfd.parte.to_numpy() == "prueba")
    oi_pr = np.flatnonzero(oi.parte.to_numpy() == "prueba")
    conjuntos = {"met": (ba.df["rt"], 0),
                 "actuales": (pd.concat([ba.bm.mod.iloc[ba.bm.mod_prueba], oi.iloc[oi_pr]]).reset_index(drop=True), 0),
                 "falsas_recientes": (nfd.iloc[nf_pr].reset_index(drop=True), 1)}
    for f in tn.fuente.unique():
        conjuntos[f] = (tn[tn.fuente == f].reset_index(drop=True), int(tn[tn.fuente == f].etiqueta.iloc[0]))
    probs = {}
    for c, cc in CONDS.items():
        for nc, (df, yv) in conjuntos.items():
            pe, jp = A._cond(cc[yv])
            X, ps = {}, []
            for (rasgo, _), cab in zip(miembros, cabezas):
                if rasgo not in X:
                    ext, sel = rasgo.split(":")
                    X[rasgo] = torch.as_tensor(E.rasgos_sel(df, ext, sel, pe, jp))
                ps.append(cab(X[rasgo]).numpy())
            p = (1 - L["peso"]) * np.mean(ps, 0) + L["peso"] * PL.predecir(m_lora, df.ruta.to_numpy(), cc[yv])
            probs[(c, nc)] = p
            print("hecho", c, nc, len(df), flush=True)
    np.savez(RAIZ / "resultados" / "sexta" / "tests_anteriores_probs.npz", **{"|".join(k): v for k, v in probs.items()})
    reales = {"test anterior": ["met", "actuales"], "test nuevo": ["flickr30k", "wikiart"]}
    falsas = {"test anterior": ["falsas_recientes"], "test nuevo": ["kandinsky22", "kandinsky3", "wuerstchen", "kolors"]}
    out = []
    for c in CONDS:
        for prueba in reales:
            pf = np.concatenate([probs[(c, f)] for f in falsas[prueba]])
            for r in reales[prueba] + ["todas"]:
                rs = reales[prueba] if r == "todas" else [r]
                m = [metricas(probs[(c, x)], pf, umbral, fr) for x in rs]
                fila = {k: float(np.mean([mm[k] for mm in m])) for k in m[0]}
                fila["f1"] = FV.f1(fila["reales_bien"], fila["falsas_bien"])
                out.append({"modelo": "sexta", "condicion": c, "prueba": prueba, "reales": r, **fila})
            for f in falsas[prueba]:
                out.append({"modelo": "sexta", "condicion": c, "prueba": prueba, "reales": "falsas:" + f,
                            "falsas_bien": float(np.mean(probs[(c, f)] >= umbral))})
    t = pd.DataFrame(out)
    viejo = pd.read_csv(RAIZ / "resultados" / "f1_test.csv")
    viejo = viejo[viejo.modelo == "nuevo"].assign(modelo="actual")
    t = pd.concat([viejo, t], ignore_index=True)
    t.round(4).to_csv(RAIZ / "resultados" / "sexta" / "tests_anteriores.csv", index=False)
    print(t[t.reales == "todas"][["modelo", "condicion", "prueba", "f1", "reales_bien", "falsas_bien", "dudosas"]]
          .round(4).to_string(index=False))
