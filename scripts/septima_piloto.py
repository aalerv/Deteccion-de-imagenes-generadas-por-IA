"""Septima ronda, piloto barato: compara extractores congelados mas grandes con el actual (CLIP ViT-L/14 de OpenAI)
con la misma receta pequena, antes de gastar horas de grafica en escalar.

Receta igual para todos: 3.000 imagenes de entrenamiento (1.500 reales y 1.500 IA de todas las fuentes de
entrenamiento, semilla fija), cada una en dos condiciones (doble JPEG "fi+90" y la cadena web "web2@0"); rasgos de
cuatro profundidades (50, 67, 83 y 100 % de los bloques: token de clase y media de parches), estandarizados, y una
regresion logistica con C elegido por validacion cruzada en el propio entrenamiento (agrupando las dos condiciones
de cada imagen). Todos con el preprocesado "recorte" (recorte central sin reducir), que conserva las huellas finas.

Desarrollo (nunca entrena pesos):
  dev1898   la prueba de 1.898 de la sexta ronda (ya consultada, ahora desarrollo), copia igualada y original.
            El umbral se elige en la mitad A y se informa en la mitad B.
  fuera     validacion con fuentes enteras fuera del entrenamiento: Qwen-Image-2512 y Lamoda (sexta), reales
            reservadas PD12M y webs, falsas de familias de validacion nuevas; doble JPEG y cadena web.

Candidatas: siglip2_512 (SigLIP2 SO400M/16 a 512 px), dinov2_reg (DINOv2 ViT-L/14 con registros), eva02 (EVA02-L/14
CLIP) y teselas (el CLIP actual con cinco recortes de 224 sin reducir: centro y esquinas). Tambien la mezcla de
cada candidata con el modelo actual (media de probabilidades) en dev1898.

    python scripts/septima_piloto.py rasgos <candidata> [...]
    python scripts/septima_piloto.py evaluar
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(RAIZ / "scripts"))

from detector_ia import ampliado as A, busqueda as B, extractores as E  # noqa: E402
from detector_ia.datos import REAL, cargar_config, cargar_indice  # noqa: E402

SAL = RAIZ / "resultados" / "septima"
D2000 = RAIZ / "pruebas_web_2000"
X = E.Extractor
CANDIDATAS = {
    "base": X("clip_L14q_recorte", "open_clip", "ViT-L-14", "openai", prep="recorte", extra={"force_quick_gelu": True}),
    # pesos bajados con curl a modelos/externos (la descarga de huggingface_hub se colgaba)
    "siglip2_512": X("siglip2_512_recorte", "open_clip", "ViT-SO400M-16-SigLIP2-512",
                     str(RAIZ / "modelos" / "externos" / "siglip2_so400m16_512.safetensors"), prep="recorte", lote=16),
    "dinov2_reg": X("dinov2_L14_reg_recorte", "timm", "vit_large_patch14_reg4_dinov2.lvd142m", prep="recorte",
                    extra={"img_size": 224, "pretrained_cfg_overlay":
                           {"file": str(RAIZ / "modelos" / "externos" / "dinov2_L14_reg4.safetensors")}}),
    "eva02": X("eva02_L14_recorte", "open_clip", "EVA02-L-14", "merged2b_s4b_b131k", prep="recorte"),
    "teselas": X("clip_L14q_recorte5", "open_clip", "ViT-L-14", "openai", prep="recorte5", lote=16,
                 extra={"force_quick_gelu": True}),
}
COND_ENT = ["fi+90", "web2@0"]
COND_FUERA = {"orig": "fi+90", "web": "web1@0"}
N_POR = 1500


def _md5(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def conjuntos():
    """DataFrames (ruta, etiqueta, grupo) de entrenamiento, de las dos copias de dev1898 y de validacion fuera."""
    f = SAL / "conjuntos.pkl"
    if f.exists():
        return pd.read_pickle(f)
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    rng = np.random.default_rng(7)
    s6 = pd.read_csv(RAIZ / "data" / "sexta" / "indice.csv")
    tiny = b.train
    reales = {"tiny": tiny[tiny.generador == REAL].ruta, "mod": ba.df["mod"].ruta.iloc[ba.bm.mod_ent],
              "oi": ba.df["oi"].ruta.iloc[ba.oi_ent], "var": ba.df["var"].ruta.iloc[ba.var_ent],
              "sexta": s6[(s6.parte == "train") & (s6.etiqueta == 0)].ruta}
    falsas = {"tiny": tiny[tiny.generador != REAL].ruta, "nf": ba.df["nf"].ruta.iloc[ba.nf_ent],
              "sexta": s6[(s6.parte == "train") & (s6.etiqueta == 1)].ruta}
    cuota_r = {"tiny": 300, "mod": 300, "oi": 300, "var": 300, "sexta": 300}
    cuota_f = {"tiny": 300, "nf": 900, "sexta": 300}
    filas = []
    for dic, cuota, y in ((reales, cuota_r, 0), (falsas, cuota_f, 1)):
        for g, rutas in dic.items():
            r = rng.choice(np.asarray(rutas), min(cuota[g], len(rutas)), replace=False)
            filas += [(x, y, g) for x in r]
    ent = pd.DataFrame(filas, columns=["ruta", "etiqueta", "grupo"])
    o = pd.read_csv(D2000 / "origen.csv")
    o = o[o.elegida == True].reset_index(drop=True)  # noqa: E712
    ig = pd.read_csv(D2000 / "igualadas.csv")
    col = "igualada" if "igualada" in ig.columns else [c for c in ig.columns if c != "archivo"][0]
    o = o.merge(ig[["archivo", col]].rename(columns={col: "archivo_ig"}), on="archivo", how="left")
    base = dict(etiqueta=(o.clase == "ia").astype(int).to_numpy(), grupo=o.fuente.to_numpy(), tipo=o.tipo.to_numpy(),
                generador=o.generador.fillna("").to_numpy(), archivo=o.archivo.to_numpy(),
                mitad=np.where([_md5(a) % 2 == 0 for a in o.archivo], "A", "B"))
    dev_or = pd.DataFrame(dict(ruta=[str(D2000 / a) for a in o.archivo], **base))
    dev_ig = pd.DataFrame(dict(ruta=[str(D2000 / a) for a in o.archivo_ig], **base))
    fuera = []
    for _, x in s6[s6.parte == "val_no_vista"].iterrows():
        fuera.append((x.ruta, int(x.etiqueta), "lamoda" if x.etiqueta == 0 else "qwen2512"))
    rv = ba.df["rv"]
    fuera += [(r, 0, "rv_" + f) for r, f in zip(*[np.asarray(c)[rng.permutation(len(rv))[:500]]
                                                    for c in (rv.ruta, rv.fuente)])]
    nfv = ba.df["nf"].iloc[rng.permutation(ba.nf_val_nuevas)[:500]]
    fuera += [(r, 1, "nf_nuevas") for r in nfv.ruta]
    fuera = pd.DataFrame(fuera, columns=["ruta", "etiqueta", "grupo"])
    out = {"ent": ent, "dev_or": dev_or, "dev_ig": dev_ig, "fuera": fuera}
    SAL.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, f)
    for k, v in out.items():
        print(k, len(v), v.groupby("etiqueta").size().to_dict(), flush=True)
    return out


def tareas():
    c = conjuntos()
    return [("ent", c["ent"], cnd) for cnd in COND_ENT] + [("dev_or", c["dev_or"], "0"), ("dev_ig", c["dev_ig"], "0")] \
        + [("fuera", c["fuera"], cnd) for cnd in COND_FUERA.values()]


def matriz(ex, df, cond):
    """Token de clase y media de parches en cuatro profundidades."""
    pe, jp = A._cond(cond)
    capas, final = E.rasgos(df, ex, pe, jp)
    if capas is None:
        return np.asarray(final, dtype=np.float32)
    n = capas.shape[1]
    ls = sorted({max(0, round(n * q) - 1) for q in (0.5, 0.67, 0.83, 1.0)})
    sel = []
    for i in range(0, len(capas), 2000):
        sel.append(np.asarray(capas[i:i + 2000, ls], dtype=np.float32).reshape(min(2000, len(capas) - i), -1))
    return np.concatenate(sel)


def cmd_rasgos(*nombres):
    for nm in nombres:
        ex = CANDIDATAS[nm]
        for clave, df, cnd in tareas():
            t = time.time()
            matriz(ex, df, cnd)
            print(nm, clave, cnd, len(df), f"{time.time() - t:.0f} s", flush=True)
        E.liberar()


def _sonda(Xe, ye, grupos):
    import torch
    from sklearn.model_selection import GroupKFold
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    def ajustar(Xa, ya, lam):
        Xt = torch.as_tensor(Xa, device=dev)
        yt = torch.as_tensor(ya, dtype=torch.float32, device=dev)
        w = torch.zeros(Xt.shape[1], device=dev, requires_grad=True)
        b0 = torch.zeros(1, device=dev, requires_grad=True)
        opt = torch.optim.LBFGS([w, b0], lr=1, max_iter=300, line_search_fn="strong_wolfe")

        def cierre():
            opt.zero_grad()
            z = Xt @ w + b0
            p = torch.nn.functional.binary_cross_entropy_with_logits(z, yt) + lam * (w * w).sum()
            p.backward()
            return p
        opt.step(cierre)
        return w.detach(), b0.detach()

    mu, sd = Xe.mean(0), Xe.std(0) + 1e-6
    Z = (Xe - mu) / sd
    mejor = None
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        pr = np.zeros(len(ye))
        for a, v in GroupKFold(3).split(Z, ye, grupos):
            w, b0 = ajustar(Z[a], ye[a], lam)
            pr[v] = (torch.as_tensor(Z[v], device=dev) @ w + b0).cpu().numpy()
        acc = ((pr > 0) == (ye == 1)).mean()
        if mejor is None or acc > mejor[0]:
            mejor = (acc, lam)
    w, b0 = ajustar(Z, ye, mejor[1])

    def predecir(Xn):
        z = (torch.as_tensor((Xn - mu) / sd, device=dev) @ w + b0).cpu().numpy()
        return 1 / (1 + np.exp(-z))
    return predecir, mejor


def f1(y, p, u):
    d = p >= u
    tp, fp, fn = (d & (y == 1)).sum(), (d & (y == 0)).sum(), (~d & (y == 1)).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn), ((~d) & (y == 0)).sum() / max(1, (y == 0).sum()), tp / max(1, (y == 1).sum())


def mejor_umbral(y, p):
    us = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))
    return float(us[int(np.argmax([f1(y, p, u)[0] for u in us]))])


def auc(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p)


def informe(nombre, c, p_ig, p_or, p_fu):
    ig, fu = c["dev_ig"], c["fuera"]
    a, bm = (ig.mitad == "A").to_numpy(), (ig.mitad == "B").to_numpy()
    y = ig.etiqueta.to_numpy()
    u = mejor_umbral(y[a], p_ig[a])
    fb, rb, ib = f1(y[bm], p_ig[bm], u)
    fo, ro, io = f1(y[bm], p_or[bm], u)
    fila = dict(modelo=nombre, umbral=round(u, 3), f1_ig_B=fb, reales_ig_B=rb, ia_ig_B=ib, auc_ig=auc(y, p_ig),
                f1_or_B=fo, reales_or_B=ro, ia_or_B=io, auc_or=auc(y, p_or))
    pais = (ig.tipo == "paisajes").to_numpy() & (y == 1)
    klein = (ig.generador.str.contains("klein")).to_numpy()
    fila["paisajes_ia_ig"] = float((p_ig[pais] >= u).mean())
    fila["klein_ig"] = float((p_ig[klein] >= u).mean())
    if p_fu is not None:
        yf = fu.etiqueta.to_numpy()
        for cnd, pf in p_fu.items():
            uf = mejor_umbral(yf, pf)
            fila[f"auc_fuera_{cnd}"] = auc(yf, pf)
            fila[f"f1_fuera_{cnd}_umbral_propio"] = f1(yf, pf, uf)[0]
            peor = min(((pf[(fu.grupo == g).to_numpy()] >= uf) == (yf[(fu.grupo == g).to_numpy()] == 1)).mean()
                       for g in fu.grupo.unique())
            fila[f"peor_grupo_fuera_{cnd}"] = float(peor)
    return fila


def cmd_evaluar(*nombres):
    c = conjuntos()
    nombres = nombres or [n for n in CANDIDATAS if (E.CACHE / CANDIDATAS[n].nombre).exists()]
    filas = []
    ig = c["dev_ig"]
    act = {}
    for cnd in ("igualada", "original"):
        p = pd.read_csv(D2000 / f"pred_sexta_{cnd}.csv")[["archivo", "puntuacion"]]
        act[cnd] = ig[["archivo"]].merge(p, on="archivo", how="left").puntuacion.to_numpy()
    filas.append(informe("actual (sexta, entrenado con todo)", c, act["igualada"], act["original"], None))
    ent = c["ent"]
    ye = np.concatenate([ent.etiqueta.to_numpy()] * len(COND_ENT)).astype(np.float32)
    gr = np.concatenate([np.arange(len(ent))] * len(COND_ENT))
    sondas = {}
    for nm in nombres:
        ex = CANDIDATAS[nm]
        t = time.time()
        Xe = np.concatenate([matriz(ex, ent, cnd) for cnd in COND_ENT])
        pred, (acc_cv, lam) = _sonda(Xe, ye, gr)
        del Xe
        p_ig, p_or = pred(matriz(ex, c["dev_ig"], "0")), pred(matriz(ex, c["dev_or"], "0"))
        p_fu = {k: pred(matriz(ex, c["fuera"], cnd)) for k, cnd in COND_FUERA.items()}
        sondas[nm] = (p_ig, p_or)
        fila = informe(f"sonda {nm}", c, p_ig, p_or, p_fu)
        fila.update(acc_cv=acc_cv, lam=lam, segundos=round(time.time() - t))
        filas.append(fila)
        filas.append(informe(f"actual + sonda {nm}", c, (act["igualada"] + p_ig) / 2, (act["original"] + p_or) / 2,
                             None))
        print(nm, "evaluada", flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(SAL / "piloto.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print(t.round(3).to_string())


if __name__ == "__main__":
    orden, args = sys.argv[1], sys.argv[2:]
    {"rasgos": cmd_rasgos, "evaluar": cmd_evaluar, "conjuntos": lambda: conjuntos()}[orden](*args)
