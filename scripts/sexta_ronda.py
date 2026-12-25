"""Sexta ronda: mas IA de 2025-2026 en los tipos flojos (paisajes, producto y estudio, ilustracion) con reales
de los mismos tipos (data/sexta, scripts/sexta_datos.py).

Validacion: la de la ronda F1 (reales reservadas PD12M y webs, reales actuales, falsas recientes de familias
vistas y nuevas) mas cuatro grupos nuevos: reales y falsas de las fuentes nuevas, de imagenes no usadas en
entrenamiento ("vista") y de una fuente entera reservada ("nueva": Lamoda y Qwen-Image 2512). Las dos clases
nuevas pasan por la misma condicion (doble JPEG en "orig", cadena web en "web"), sin atajo de formato.

Candidatos, de barato a caro:
  actual         modelo de la app (3 MLP + LoRA 0,25), umbral 0,58
  actual_umbral  el mismo con umbral, franja y calibracion nuevos
  mlp6           cabezas MLP reentrenadas con los datos nuevos + LoRA actual
  mlp6+lora6     cabezas nuevas + LoRA afinado con los datos nuevos

    python scripts/sexta_ronda.py rasgos
    python scripts/sexta_ronda.py actual
    python scripts/sexta_ronda.py mlp [repeticiones]
    python scripts/sexta_ronda.py lora
    python scripts/sexta_ronda.py elegir
"""
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

import f1_validacion as FV  # noqa: E402
import piloto_lora_web as PL  # noqa: E402
from detector_ia import ampliado as A, busqueda as B, extractores as E, lora, sonda  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402
from detector_ia.detector import Detector, _Cabeza, _estado_cabeza  # noqa: E402

SAL = RAIZ / "resultados" / "sexta"
RASGOS = [FV.C13, FV.CP13, FV.CP8]
MLPS = ["mlp", "mlp_grande", "mlp_s1"]
COND6_ENT = "fi+90|mitad@fi+90|web2@0"
COND6_VAL = {"orig": "fi+90", "web": "web1@0"}
REALES = ["rv", "act", "r6_vista", "r6_nueva"]
FALSAS = ["nf_vistas", "nf_nuevas", "f6_vista", "f6_nueva"]


def df6():
    d = pd.read_csv(RAIZ / "data" / "sexta" / "indice.csv")
    return d


def grupos6(d):
    ia = d.etiqueta.to_numpy() == 1
    return {"r6_vista": np.flatnonzero(~ia & (d.parte == "val").to_numpy()),
            "r6_nueva": np.flatnonzero(~ia & (d.parte == "val_no_vista").to_numpy()),
            "f6_vista": np.flatnonzero(ia & (d.parte == "val").to_numpy()),
            "f6_nueva": np.flatnonzero(ia & (d.parte == "val_no_vista").to_numpy())}


def matriz6(d, rasgo, cond):
    ext, sel = rasgo.split(":")
    return E.rasgos_sel(d, ext, sel, *A._cond(cond))


def cmd_rasgos():
    d = df6()
    conds = sorted(set(COND6_ENT.split("|")) | set(COND6_VAL.values()))
    for r in RASGOS:
        for c in conds:
            t = time.time()
            matriz6(d, r, c)
            print(r, c, f"{time.time() - t:.0f} s", flush=True)


def probs_cabezas6(cabezas, d):
    """Media de las cabezas sobre los grupos nuevos de validacion."""
    out = {}
    g6 = grupos6(d)
    for c, cond in COND6_VAL.items():
        X = {r: torch.as_tensor(matriz6(d, r, cond)) for r in RASGOS}
        ps = [_Cabeza(e, "cpu")(X[r]).numpy() for r, e in cabezas]
        p = np.mean(ps, 0)
        for g, ix in g6.items():
            out[f"{g}|{c}"] = p[ix]
    return out


def probs_lora6(m, d):
    out = {}
    for g, ix in grupos6(d).items():
        for c, cond in COND6_VAL.items():
            out[f"{g}|{c}"] = PL.predecir(m, d.ruta.to_numpy()[ix], cond)
    return out


def cargar_lora(nombre):
    L = torch.load(RAIZ / "modelos" / f"{nombre}.pt", weights_only=False)
    m = lora.ClipLoRA(capa=L["args"]["capa"], desde=L["args"]["desde"], rango=L["args"]["rango"])
    m.load_state_dict(L["estado"], strict=False)
    return m.to(lora.DISP).eval(), L


def cmd_actual():
    """Probabilidades del modelo actual (cabezas de la ronda F1 y LoRA total) en los grupos nuevos."""
    SAL.mkdir(parents=True, exist_ok=True)
    d = df6()
    for n in MLPS:
        cab = torch.load(FV.SALIDA / f"{n}_cabezas.pt", weights_only=False)
        np.savez(SAL / f"{n}_val6.npz", **probs_cabezas6(cab, d))
        print(n, "hecho", flush=True)
    m, _ = cargar_lora("lora_total")
    np.savez(SAL / "lora_total_val6.npz", **probs_lora6(m, d))
    print("lora_total hecho", flush=True)


def cmd_mlp(rep=2):
    """Cabezas MLP reentrenadas con los datos de la ronda F1 + los nuevos de entrenamiento (repetidos rep veces)."""
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    d = df6()
    ent6 = np.flatnonzero((d.parte == "train").to_numpy())
    y6 = d.etiqueta.to_numpy()[ent6].astype(np.float32)
    rng = np.random.default_rng(cfg["semilla"])
    gen = b.train.generador.to_numpy()
    falsas = np.flatnonzero(gen != REAL)
    reales = rng.permutation(np.flatnonzero(gen == REAL))
    nf = ba.nf_ent
    k_in, k_mod, k_oi, k_var = A.reparto_reales(len(falsas) + len(nf), 0.30, 0.30, len(reales), len(ba.bm.mod_ent),
                                                len(ba.oi_ent), 0.25, len(ba.var_ent))
    filas = {"rv": ("rv", None, 0), "act": (None, None, 0), "nf_vistas": ("nf", ba.nf_val_vistas, 1),
             "nf_nuevas": ("nf", ba.nf_val_nuevas, 1)}
    for nombre in MLPS:
        probs, cabezas = {}, []
        for r, cab in FV.CONFIGS[nombre]:
            X, y = A.datos_entrenamiento(ba, r, A.CONDS, reales[:k_in], falsas, ba.bm.mod_ent[:k_mod],
                                         ba.oi_ent[:k_oi], nf, ba.var_ent[:k_var])
            X6 = np.concatenate([matriz6(d, r, c)[ent6] for c in COND6_ENT.split("|")] * rep)
            Y6 = np.concatenate([y6] * (len(COND6_ENT.split("|")) * rep))
            X, y = np.concatenate([X, X6]), np.concatenate([y, Y6])
            del X6
            m = sonda.crear(cab).fit(X, y)
            del X
            cabezas.append((r, _estado_cabeza(m)))
            for g, (grupo, ix, yv) in filas.items():
                for c, cc in FV.COND_VAL.items():
                    if g == "act":
                        Xe = np.r_[ba.matriz(r, "mod", cc[0])[ba.bm.mod_val], ba.matriz(r, "oi", cc[0])[ba.oi_val]]
                    else:
                        Xe = ba.matriz(r, grupo, cc[yv])
                        Xe = Xe if ix is None else Xe[ix]
                    probs.setdefault(f"{g}|{c}", []).append(m.predict_proba(Xe))
            print(nombre, r, "hecho", flush=True)
        probs = {k: np.mean(v, 0) for k, v in probs.items()}
        np.savez(SAL / f"s6_{nombre}_val.npz", **probs)
        np.savez(SAL / f"s6_{nombre}_val6.npz", **probs_cabezas6(cabezas, d))
        torch.save(cabezas, SAL / f"s6_{nombre}_cabezas.pt")


def cmd_lora(n_viejas=20000, rep=2, epocas=1, lr=1e-4, lr_cab=3e-4, lote=32):
    """Afina el LoRA actual una epoca con una muestra de los datos anteriores y los nuevos (repetidos rep veces)."""
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    d = df6()
    ent = d[d.parte == "train"]
    filas = PL.filas_entrenamiento(b, ba, n_viejas, semilla=6)
    filas += [(r, int(y), COND6_ENT) for r, y in zip(ent.ruta, ent.etiqueta)] * rep
    random.Random(6).shuffle(filas)
    print("entrenamiento:", len(filas), "imagenes", flush=True)
    m, L = cargar_lora("lora_total")
    m.train()
    torch.manual_seed(6)
    random.seed(6)
    carga = torch.utils.data.DataLoader(PL.Conjunto(filas, m.prep, True), batch_size=lote, shuffle=True, drop_last=True,
                                        num_workers=8, persistent_workers=True,
                                        generator=torch.Generator().manual_seed(6))
    pl = [p for nm, p in m.named_parameters() if p.requires_grad and not nm.startswith(("cabeza", "norma"))]
    pc = list(m.cabeza.parameters()) + list(m.norma.parameters())
    opt = torch.optim.AdamW([{"params": pl, "lr": lr}, {"params": pc, "lr": lr_cab}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_cab], total_steps=epocas * len(carga), pct_start=0.1)
    esc = torch.amp.GradScaler()
    bce = torch.nn.BCEWithLogitsLoss()
    t0 = time.time()
    for ep in range(epocas):
        tot, k = 0.0, 0
        for x, t in carga:
            x, t = x.to(lora.DISP, non_blocking=True), t.to(lora.DISP)
            with torch.autocast("cuda", dtype=torch.float16):
                perdida = bce(m(x), t)
            opt.zero_grad(set_to_none=True)
            esc.scale(perdida).backward()
            esc.step(opt)
            esc.update()
            sched.step()
            tot += perdida.item(); k += 1
            if k % 200 == 0:
                print(f"  paso {k}/{len(carga)} perdida {tot / k:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        print(f"epoca {ep + 1}: perdida {tot / k:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    m.eval()
    estado = {k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad}
    args = dict(L["args"], afinado_sexta={"n_viejas": n_viejas, "rep": rep, "epocas": epocas, "lr": lr})
    torch.save({"args": args, "estado": estado}, RAIZ / "modelos" / "lora_sexta.pt")
    probs = {}
    for g, (rutas, y) in PL.grupos_validacion(ba).items():
        for c, cc in PL.COND_VAL.items():
            probs[f"{g}|{c}"] = PL.predecir(m, rutas, cc[y])
    np.savez(SAL / "lora_sexta_val.npz", **probs)
    np.savez(SAL / "lora_sexta_val6.npz", **probs_lora6(m, d))
    print(f"FIN {(time.time() - t0) / 60:.1f} min", flush=True)


# ------------------------------------------------------------------ eleccion
def cargar_npz(nombre):
    """Grupos anteriores (resultados/f1 o resultados/sexta) + grupos nuevos (resultados/sexta/*_val6.npz)."""
    viejo = SAL / f"{nombre}_val.npz"
    p = dict(np.load(viejo if viejo.exists() else FV.SALIDA / f"{nombre}_val.npz"))
    p.update(dict(np.load(SAL / f"{nombre}_val6.npz")))
    return p


CANDIDATOS = {  # nombre -> (cabezas, lora, peso)
    "actual": (MLPS, "lora_total", 0.25),
    "mlp6": (["s6_" + n for n in MLPS], "lora_total", 0.25),
    "mlp6+lora6": (["s6_" + n for n in MLPS], "lora_sexta", 0.25),
    "mlp6+lora6_40": (["s6_" + n for n in MLPS], "lora_sexta", 0.40),
}


def probs_candidato(nombre):
    cabs, lo, w = CANDIDATOS[nombre]
    ps = [cargar_npz(n) for n in cabs]
    pl = cargar_npz(lo)
    return {k: (1 - w) * np.mean([p[k] for p in ps], 0) + w * pl[k] for k in ps[0]}


def puntuar(p, u):
    res, peor = {}, 1.0
    for c in COND6_VAL:
        r = {g: np.mean(p[f"{g}|{c}"] < u) for g in REALES}
        f = {g: np.mean(p[f"{g}|{c}"] >= u) for g in FALSAS}
        res[c] = FV.f1(np.mean(list(r.values())), np.mean(list(f.values())))
        res[f"{c}_reales"] = np.mean(list(r.values()))
        res[f"{c}_falsas"] = np.mean(list(f.values()))
        for g, v in {**r, **f}.items():
            res[f"{c}_{g}"] = v
        for rv in r.values():
            for fv in f.values():
                peor = min(peor, FV.f1(rv, fv))
    res["criterio"] = (res["orig"] + res["web"]) / 2
    res["peor"] = peor
    return res


def mejor_umbral(p, min_reales_web=0.95):
    us = np.round(np.arange(0.10, 0.901, 0.01), 2)
    rs = [(puntuar(p, u), u) for u in us]
    validos = [t for t in rs if t[0]["web_reales"] >= min_reales_web] or rs
    r, u = max(validos, key=lambda t: (t[0]["criterio"] + t[0]["peor"]) / 2)
    return u, r


def dudosas(p, fr):
    tot = {}
    for c in COND6_VAL:
        for g in REALES + FALSAS:
            x = p[f"{g}|{c}"]
            tot[f"{c}_{g}"] = np.mean((x >= fr[0]) & (x < fr[1]))
    return tot


def cmd_elegir():
    filas = []
    for n in CANDIDATOS:
        try:
            p = probs_candidato(n)
        except FileNotFoundError as e:
            print("falta", n, e)
            continue
        variantes = [(n, None)] if n != "actual" else [("actual", 0.58), ("actual_umbral", None)]
        for nombre, u_fijo in variantes:
            if u_fijo is None:
                u, ra = mejor_umbral({k: v[0::2] for k, v in p.items()})
            else:
                u, ra = u_fijo, puntuar({k: v[0::2] for k, v in p.items()}, u_fijo)
            rb = puntuar({k: v[1::2] for k, v in p.items()}, u)
            filas.append({"nombre": nombre, "u": u, "A": ra["criterio"], "A_peor": ra["peor"],
                          "A_obj": (ra["criterio"] + ra["peor"]) / 2, **{f"B_{k}": v for k, v in rb.items()}})
    t = pd.DataFrame(filas)
    t.round(4).to_csv(SAL / "eleccion.csv", index=False)
    print(t[["nombre", "u", "A", "A_peor", "A_obj", "B_criterio", "B_peor", "B_orig", "B_web", "B_web_reales",
             "B_web_falsas"]].round(4).to_string(index=False))
    ok = t[(t.nombre != "actual") & (t.B_web_reales >= 0.95)]
    ok = ok if len(ok) else t[t.nombre != "actual"]
    eleg = ok.loc[ok.A_obj.idxmax()]
    nombre, u = eleg.nombre, float(eleg.u)
    base = "actual" if nombre == "actual_umbral" else nombre
    p = probs_candidato(base)
    pr = np.concatenate([p[f"{g}|{c}"] for g in REALES for c in COND6_VAL])
    pf = np.concatenate([p[f"{g}|{c}"] for g in FALSAS for c in COND6_VAL])
    y = np.r_[np.zeros(len(pr)), np.ones(len(pf))]
    cal = FV.platt(np.r_[pr, pf], y)
    fr = FV.franja(np.r_[pr, pf], y, u)[0]
    du = dudosas(p, fr)
    res = puntuar(p, u)
    print("elegido", nombre, "umbral", u, "platt", cal, "franja", fr)
    print("validacion completa:", json.dumps({k: round(float(v), 4) for k, v in res.items()}))
    print("dudosas:", json.dumps({k: round(float(v), 3) for k, v in du.items()}))
    # actual con su umbral y franja, para comparar dudosas
    pa = probs_candidato("actual")
    print("actual (0,58):", json.dumps({k: round(float(v), 4) for k, v in puntuar(pa, 0.58).items()}))
    print("dudosas actual:", json.dumps({k: round(float(v), 3) for k, v in dudosas(pa, (0.19, 0.84)).items()}))
    (SAL / "eleccion.json").write_text(json.dumps({"elegido": nombre, "umbral": u, "platt": cal, "franja": fr},
                                                  indent=2), encoding="utf-8")
    # por tipo y fuente en los grupos nuevos
    d = df6()
    g6 = grupos6(d)
    filas = []
    for nm, pp, uu in (("actual", pa, 0.58), (nombre, p, u)):
        for c in COND6_VAL:
            for g, ix in g6.items():
                sub = d.iloc[ix]
                x = pp[f"{g}|{c}"]
                bien = (x >= uu) if g.startswith("f") else (x < uu)
                for (tipo, fuente), k in sub.groupby(["tipo", "fuente"]).indices.items():
                    filas.append({"modelo": nm, "cond": c, "grupo": g, "tipo": tipo, "fuente": fuente,
                                  "n": len(k), "bien": float(bien[k].mean())})
    tt = pd.DataFrame(filas)
    tt.round(4).to_csv(SAL / "validacion_por_tipo.csv", index=False)
    print(tt.pivot_table(index=["grupo", "tipo"], columns=["modelo", "cond"], values="bien").round(3).to_string())
    # modelo
    cabs, lo, w = CANDIDATOS[base]
    cabezas = [m for n in cabs for m in torch.load((SAL if n.startswith("s6_") else FV.SALIDA) / f"{n}_cabezas.pt",
                                                   weights_only=False)]
    L = torch.load(RAIZ / "modelos" / f"{lo}.pt", weights_only=False)
    Detector.guardar(RAIZ / "modelos" / "detector_sexta.pt",
                     "CLIP ViT-L/14: cabezas MLP sobre capas intermedias + afinado LoRA", cabezas, 256, u,
                     calibracion=cal, franja=fr, lora={"args": L["args"], "estado": L["estado"], "peso": w})
    print("guardado modelos/detector_sexta.pt")


if __name__ == "__main__":
    ac = sys.argv[1]
    if ac == "rasgos":
        cmd_rasgos()
    elif ac == "actual":
        cmd_actual()
    elif ac == "mlp":
        cmd_mlp(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    elif ac == "lora":
        cmd_lora()
    elif ac == "elegir":
        cmd_elegir()
