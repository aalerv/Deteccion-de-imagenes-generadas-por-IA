"""Ronda F1: eleccion final en validacion, modelo de la app y evaluacion unica en los test.

1. Eleccion (solo validacion, resultados/f1/*_val.npz de scripts/f1_validacion.py y scripts/piloto_lora_web.py):
   combinacion y umbral en la mitad A de cada grupo, resultado en la mitad B; calibracion de Platt
   y franja dudosa con toda la validacion.
2. Guarda modelos/detector_f1.pt: cabezas MLP (tres variantes sobre tres rasgos de CLIP) + CLIP con LoRA.
3. Test, una sola vez, con el modelo nuevo, el actual (modelos/detector.pt) y el general:
   - test anterior: reales del Met y actuales (Unsplash/COCO/Open Images) frente a falsas recientes de prueba;
   - test nuevo: reales de Flickr30k y WikiArt (sin las que se parecen a imagenes de entrenamiento) frente a
     Kandinsky 2.2, Kandinsky 3, Wuerstchen y Kolors;
   en original (falsas con doble JPEG, sin atajo de formato) y con la cadena web.

    python scripts/evaluar_f1.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import f1_validacion as FV  # noqa: E402
from f1_validacion import franja, platt  # noqa: E402
from detector_ia import ampliado as A, busqueda as B, extractores as E, lora  # noqa: E402
from detector_ia.datos import cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import Detector, _Cabeza  # noqa: E402

MLPS = ["mlp", "mlp_grande", "mlp_s1"]
LORA = "lora_total"
CANDIDATOS = {"mlp3": (MLPS, 0.0), "mlp3+lora25": (MLPS, 0.25), "mlp3+lora40": (MLPS, 0.40)}
CONDS = {"original": {0: "0", 1: "fi+90"}, "web": {0: "web1@0", 1: "web1@0"}}


def combinar(mlps, peso, lora_p):
    p = np.mean([mlps[n] for n in MLPS], 0)
    return p if peso == 0 else (1 - peso) * p + peso * lora_p


def val_probs(nombre):
    ms, peso = CANDIDATOS[nombre]
    d = {n: FV.cargar(n) for n in ms}
    lp = FV.cargar(LORA) if peso else None
    return {k: combinar({n: d[n][k] for n in ms}, peso, lp[k] if peso else None) for k in d[ms[0]]}


def metricas(pr, pf, u, fr):
    r, f = np.mean(pr < u), np.mean(pf >= u)
    out = {"reales_bien": r, "falsas_bien": f, "f1": FV.f1(r, f), "acc_1a1": (r + f) / 2}
    if fr:
        dr, df_ = (pr >= fr[0]) & (pr < fr[1]), (pf >= fr[0]) & (pf < fr[1])
        out["dudosas"] = (dr.mean() + df_.mean()) / 2
        out["reales_ia_seguro"] = np.mean(pr >= fr[1])
        out["falsas_real_seguro"] = np.mean(pf < fr[0])
    return out


if __name__ == "__main__":
    # ---------------------------------------------------------------- 1. eleccion
    filas = []
    for n in CANDIDATOS:
        p = val_probs(n)
        u, ra = FV.mejor_umbral({k: v[0::2] for k, v in p.items()})
        rb = FV.puntuar({k: v[1::2] for k, v in p.items()}, u)
        filas.append({"nombre": n, "u": u, "A": ra["criterio"], "A_peor": ra["peor"], "B": rb["criterio"],
                      "B_peor": rb["peor"], "B_orig": rb["orig"], "B_web": rb["web"]})
    base = FV.cargar("log")
    u0, ra0 = FV.mejor_umbral({k: v[0::2] for k, v in base.items()})
    rb0 = FV.puntuar({k: v[1::2] for k, v in base.items()}, u0)
    filas.append({"nombre": "log (config. actual)", "u": u0, "A": ra0["criterio"], "A_peor": ra0["peor"],
                  "B": rb0["criterio"], "B_peor": rb0["peor"], "B_orig": rb0["orig"], "B_web": rb0["web"]})
    t = pd.DataFrame(filas)
    print(t.round(4).to_string(index=False), flush=True)
    t.round(4).to_csv(RAIZ / "resultados" / "f1_eleccion.csv", index=False)
    elegido = t.iloc[t.iloc[:-1].A.idxmax()]
    nombre, u = elegido.nombre, float(elegido.u)
    pv = val_probs(nombre)
    pr = np.r_[pv["rv|orig"], pv["act|orig"], pv["rv|web"], pv["act|web"]]
    pf = np.r_[pv["nf_vistas|orig"], pv["nf_nuevas|orig"], pv["nf_vistas|web"], pv["nf_nuevas|web"]]
    y = np.r_[np.zeros(len(pr)), np.ones(len(pf))]
    cal = platt(np.r_[pr, pf], y)
    fr = franja(np.r_[pr, pf], y, u)[0]
    print("elegido", nombre, "umbral", u, "platt", cal, "franja", fr, flush=True)

    # ---------------------------------------------------------------- 2. modelo
    cabezas = [m for n in CANDIDATOS[nombre][0] for m in torch.load(FV.SALIDA / f"{n}_cabezas.pt", weights_only=False)]
    peso = CANDIDATOS[nombre][1]
    L = torch.load(RAIZ / "modelos" / f"{LORA}.pt", weights_only=False) if peso else None
    destino = RAIZ / "modelos" / "detector_f1.pt"
    Detector.guardar(destino, "CLIP ViT-L/14: cabezas MLP sobre capas intermedias" + (" + afinado LoRA" if peso else ""),
                     cabezas, 256, u, calibracion=cal, franja=fr,
                     lora={"args": L["args"], "estado": L["estado"], "peso": peso} if peso else None)
    (RAIZ / "resultados" / "f1_eleccion.json").write_text(json.dumps(
        {"elegido": nombre, "umbral": u, "platt": cal, "franja": fr, "peso_lora": peso}, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- 3. test (una vez)
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    tn = pd.read_csv(RAIZ / "data" / "test_nuevo" / "indice.csv")
    dup = pd.read_csv(RAIZ / "data" / "test_nuevo" / "duplicados.csv")
    tn = tn[~tn.ruta.isin(dup.ruta[dup.duplicada])].reset_index(drop=True)
    tn["ruta"] = [str(RAIZ / "data" / "test_nuevo" / r) for r in tn.ruta]
    nfd = ba.df["nf"]
    nf_pr = np.flatnonzero(nfd.parte.to_numpy() == "prueba")
    oi = ba.df["oi"]
    oi_pr = np.flatnonzero(oi.parte.to_numpy() == "prueba")
    conjuntos = {  # nombre -> (DataFrame, etiqueta)
        "met": (ba.df["rt"], 0),
        "actuales": (pd.concat([ba.bm.mod.iloc[ba.bm.mod_prueba], oi.iloc[oi_pr]]).reset_index(drop=True), 0),
        "falsas_recientes": (nfd.iloc[nf_pr].reset_index(drop=True), 1),
    }
    for f in tn.fuente.unique():
        conjuntos[f] = (tn[tn.fuente == f].reset_index(drop=True), int(tn[tn.fuente == f].etiqueta.iloc[0]))

    class Ligero:
        def __init__(self, ruta):
            paq = torch.load(ruta, map_location="cpu", weights_only=False)
            self.miembros, self.umbral = paq["miembros"], float(paq["umbral"])
            self.franja = tuple(paq["franja"]) if paq.get("franja") else None
            self.cabezas = [_Cabeza(e, "cpu") for _, e in self.miembros]
            self.lora = paq.get("lora")

    modelos = {"nuevo": Ligero(destino), "actual": Ligero(RAIZ / "modelos" / "detector.pt"),
               "general": Ligero(RAIZ / "modelos" / "detector_general.pt")}
    # probabilidades de las cabezas (rasgos en cache) y del LoRA (imagenes)
    m_lora = None
    if peso:
        m_lora = lora.ClipLoRA(capa=L["args"]["capa"], desde=L["args"]["desde"], rango=L["args"]["rango"])
        m_lora.load_state_dict(L["estado"], strict=False)
        m_lora = m_lora.to(lora.DISP).eval()
    import piloto_lora_web as PL  # noqa: E402  (scripts/ esta en sys.path al ejecutar este script)
    probs = {}
    for c, cc in CONDS.items():
        for nc, (df, yv) in conjuntos.items():
            pe, jp = A._cond(cc[yv])
            X = {}
            for nm, det in modelos.items():
                ps = []
                for (rasgo, _), cab in zip(det.miembros, det.cabezas):
                    if rasgo not in X:
                        ext, sel = rasgo.split(":")
                        X[rasgo] = torch.as_tensor(E.rasgos_sel(df, ext, sel, pe, jp))
                    ps.append(cab(X[rasgo]).numpy())
                p = np.mean(ps, 0)
                if det.lora:
                    pl = PL.predecir(m_lora, df.ruta.to_numpy(), cc[yv])
                    p = (1 - det.lora["peso"]) * p + det.lora["peso"] * pl
                probs[(nm, c, nc)] = p
            print("hecho", c, nc, len(df), flush=True)
    np.savez(RAIZ / "resultados" / "f1" / "test_probs.npz", **{"|".join(k): v for k, v in probs.items()})
    reales = {"test anterior": ["met", "actuales"], "test nuevo": ["flickr30k", "wikiart"]}
    falsas = {"test anterior": ["falsas_recientes"], "test nuevo": ["kandinsky22", "kandinsky3", "wuerstchen", "kolors"]}
    out = []
    for nm, det in modelos.items():
        for c in CONDS:
            for prueba in reales:
                pf = np.concatenate([probs[(nm, c, f)] for f in falsas[prueba]])
                for r in reales[prueba] + ["todas"]:
                    rs = reales[prueba] if r == "todas" else [r]
                    # "todas": cada fuente de reales pesa lo mismo
                    m = [metricas(probs[(nm, c, x)], pf, det.umbral, det.franja) for x in rs]
                    fila = {k: float(np.mean([mm[k] for mm in m])) for k in m[0]}
                    fila["f1"] = FV.f1(fila["reales_bien"], fila["falsas_bien"])
                    out.append({"modelo": nm, "condicion": c, "prueba": prueba, "reales": r, **fila})
                for f in falsas[prueba]:
                    out.append({"modelo": nm, "condicion": c, "prueba": prueba, "reales": "falsas:" + f,
                                "falsas_bien": float(np.mean(probs[(nm, c, f)] >= det.umbral))})
    t = pd.DataFrame(out)
    t.round(4).to_csv(RAIZ / "resultados" / "f1_test.csv", index=False)
    print(t[t.reales == "todas"][["modelo", "condicion", "prueba", "f1", "reales_bien", "falsas_bien", "dudosas"]]
          .round(4).to_string(index=False))
