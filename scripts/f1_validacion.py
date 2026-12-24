"""Ronda F1: sondas sobre la cache compacta con una sola particion de validacion (la misma del piloto LoRA).

Entrena con la particion de entrenamiento de todos los grupos y mide en validacion:
  reales: rv (PD12M y webs, fuentes reservadas) y act (Unsplash/COCO/Open Images de validacion);
  falsas: falsas recientes de validacion (familias vistas y nuevas);
en original y en web. Guarda las probabilidades en resultados/f1/<nombre>_val.npz.

    python scripts/f1_validacion.py log mlp
    python scripts/f1_validacion.py --puntuar log mlp lora_piloto log+lora_piloto
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

C13, CP13, CP8 = "clip_L14q:c13", "clip_L14q_recorte:cp13-23m", "clip_L14q_recorte:cp8-12m"
CONFIGS = {
    "log": [(C13, {"C": 9e-4, "max_iter": 100}), (CP13, {"C": 3e-3, "max_iter": 100}), (CP8, {"C": 3e-3, "max_iter": 100})],
    "mlp": [(r, {"tipo": "mlp", "oculta": 512, "dropout": 0.5, "wd": 0.05, "epocas": 8, "lr": 1e-3}) for r in (C13, CP13, CP8)],
    "mlp_fuerte": [(r, {"tipo": "mlp", "oculta": 256, "dropout": 0.6, "wd": 0.2, "epocas": 6, "lr": 5e-4}) for r in (C13, CP13, CP8)],
    "mlp_grande": [(r, {"tipo": "mlp", "oculta": 1024, "dropout": 0.5, "wd": 0.05, "epocas": 12, "lr": 1e-3}) for r in (C13, CP13, CP8)],
    "mlp_s1": [(r, {"tipo": "mlp", "oculta": 512, "dropout": 0.5, "wd": 0.05, "epocas": 8, "lr": 1e-3, "semilla": 1}) for r in (C13, CP13, CP8)],
    "log_C3": [(C13, {"C": 3e-3, "max_iter": 100}), (CP13, {"C": 1e-2, "max_iter": 100}), (CP8, {"C": 1e-2, "max_iter": 100})],
}
COND_VAL = {"orig": {0: "0", 1: "fi+90"}, "web": {0: "web1@0", 1: "web1@0"}}
SALIDA = RAIZ / "resultados" / "f1"



# Calibracion de Platt y franja dudosa (las mismas que en la tercera y cuarta ronda).
def platt(p, y):
    z = _torch().as_tensor(np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)), dtype=_torch().float64)
    t = _torch().as_tensor(y, dtype=_torch().float64)
    w = _torch().where(t > 0, 0.5 / t.mean(), 0.5 / (1 - t.mean()))  # clases equilibradas
    ab = _torch().tensor([1.0, 0.0], dtype=_torch().float64, requires_grad=True)
    opt = _torch().optim.LBFGS([ab], max_iter=200)
    def cierre():
        opt.zero_grad(); l = (w * _torch().nn.functional.binary_cross_entropy_with_logits(ab[0] * z + ab[1], t, reduction="none")).mean(); l.backward(); return l
    opt.step(cierre)
    return {"a": float(ab[0]), "b": float(ab[1])}

def franja(p, y, u, max_duda=0.10):
    """Franja [bajo, alto) alrededor del umbral con como mucho max_duda de imagenes dudosas
    (clases equilibradas) y la mejor exactitud equilibrada fuera de ella."""
    wr, wf = (y == 0), (y == 1)
    mejor = (None, -1)
    for lo in np.arange(0.05, u + 1e-9, 0.01):
        for hi in np.arange(u, 0.95, 0.01):
            d = (p >= lo) & (p < hi)
            duda = 0.5 * d[wr].mean() + 0.5 * d[wf].mean()
            if duda > max_duda:
                continue
            ok_r = ((p < lo) & wr).sum() / max(1, (~d & wr).sum()); ok_f = ((p >= hi) & wf).sum() / max(1, (~d & wf).sum())
            acc = 0.5 * ok_r + 0.5 * ok_f
            if acc > mejor[1]:
                mejor = ((round(float(lo), 2), round(float(hi), 2)), acc, duda)
    return mejor


def _torch():
    import torch
    return torch


def f1(r, f):
    """F1 (positiva = IA) con tantas reales como falsas: r = reales bien, f = falsas bien."""
    return 2 * f / (2 * f + (1 - r) + (1 - f))


def puntuar(p, u):
    """F1 por condicion; criterio = media de original y web; peor = el minimo de todos los cortes."""
    res, peor = {}, 1.0
    for c in COND_VAL:
        r_rv, r_act = np.mean(p[f"rv|{c}"] < u), np.mean(p[f"act|{c}"] < u)
        f_v, f_n = np.mean(p[f"nf_vistas|{c}"] >= u), np.mean(p[f"nf_nuevas|{c}"] >= u)
        f_all = np.mean(np.r_[p[f"nf_vistas|{c}"], p[f"nf_nuevas|{c}"]] >= u)
        res[c] = f1((r_rv + r_act) / 2, f_all)
        res[f"{c}_reales_rv"], res[f"{c}_reales_act"], res[f"{c}_falsas"] = r_rv, r_act, f_all
        res[f"{c}_falsas_nuevas"] = f_n
        for r in (r_rv, r_act):
            for f in (f_v, f_n):
                peor = min(peor, f1(r, f))
    res["criterio"] = (res["orig"] + res["web"]) / 2
    res["peor"] = peor
    return res


def mejor_umbral(p):
    us = np.round(np.arange(0.10, 0.901, 0.01), 2)
    rs = [(puntuar(p, u), u) for u in us]
    r, u = max(rs, key=lambda t: t[0]["criterio"])
    return u, r


def cargar(nombre):
    """Probabilidades de un nombre, o la media de varios unidos por '+' (con pesos 'nombre*2')."""
    partes = []
    for t in nombre.split("+"):
        n, _, w = t.partition("*")
        partes.append((dict(np.load(SALIDA / f"{n}_val.npz")), float(w or 1)))
    tot = sum(w for _, w in partes)
    return {k: sum(d[k] * w for d, w in partes) / tot for k in partes[0][0]}


def entrenar(nombres):
    import torch
    from detector_ia import ampliado as A, busqueda as B, sonda
    from detector_ia.detector import _estado_cabeza
    from detector_ia.datos import REAL, cargar_config, cargar_indice
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    rng = np.random.default_rng(cfg["semilla"])
    gen = b.train.generador.to_numpy()
    falsas = np.flatnonzero(gen != REAL)
    reales = rng.permutation(np.flatnonzero(gen == REAL))
    nf = ba.nf_ent
    k_in, k_mod, k_oi, k_var = A.reparto_reales(len(falsas) + len(nf), 0.30, 0.30, len(reales), len(ba.bm.mod_ent),
                                                len(ba.oi_ent), 0.25, len(ba.var_ent))
    filas = {"rv": ("rv", None, 0), "act": (None, None, 0), "nf_vistas": ("nf", ba.nf_val_vistas, 1),
             "nf_nuevas": ("nf", ba.nf_val_nuevas, 1)}
    SALIDA.mkdir(parents=True, exist_ok=True)
    for nombre in nombres:
        probs, cabezas = {}, []
        for r, cab in CONFIGS[nombre]:
            X, y = A.datos_entrenamiento(ba, r, A.CONDS, reales[:k_in], falsas, ba.bm.mod_ent[:k_mod],
                                         ba.oi_ent[:k_oi], nf, ba.var_ent[:k_var])
            m = sonda.crear(cab).fit(X, y)
            del X
            cabezas.append((r, _estado_cabeza(m)))
            for g, (grupo, ix, yv) in filas.items():
                for c, cc in COND_VAL.items():
                    if g == "act":
                        Xe = np.r_[ba.matriz(r, "mod", cc[0])[ba.bm.mod_val], ba.matriz(r, "oi", cc[0])[ba.oi_val]]
                    else:
                        Xe = ba.matriz(r, grupo, cc[yv])
                        Xe = Xe if ix is None else Xe[ix]
                    probs.setdefault(f"{g}|{c}", []).append(m.predict_proba(Xe))
            print(nombre, r, "hecho", flush=True)
        probs = {k: np.mean(v, 0) for k, v in probs.items()}
        np.savez(SALIDA / f"{nombre}_val.npz", **probs)
        torch.save(cabezas, SALIDA / f"{nombre}_cabezas.pt")
        u, res = mejor_umbral(probs)
        print(nombre, u, json.dumps({k: round(float(v), 4) for k, v in res.items()}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("nombres", nargs="+")
    ap.add_argument("--puntuar", action="store_true")
    ap.add_argument("--mitades", action="store_true",
                    help="umbral en la mitad A de cada grupo (filas pares) y resultado en la mitad B (impares)")
    a = ap.parse_args()
    if a.mitades:
        for n in a.nombres:
            p = cargar(n)
            u, ra = mejor_umbral({k: v[0::2] for k, v in p.items()})
            rb = puntuar({k: v[1::2] for k, v in p.items()}, u)
            print(f"{n:40s} u={u:.2f} | A {ra['criterio']:.4f} peor {ra['peor']:.4f} | B {rb['criterio']:.4f} "
                  f"peor {rb['peor']:.4f} orig {rb['orig']:.4f} web {rb['web']:.4f}")
    elif a.puntuar:
        for n in a.nombres:
            u, res = mejor_umbral(cargar(n))
            print(f"{n:32s} u={u:.2f} criterio {res['criterio']:.4f} peor {res['peor']:.4f} | orig {res['orig']:.4f} "
                  f"web {res['web']:.4f} | web: rv {res['web_reales_rv']:.3f} act {res['web_reales_act']:.3f} "
                  f"falsas {res['web_falsas']:.3f} nuevas {res['web_falsas_nuevas']:.3f}")
    else:
        entrenar(a.nombres)
