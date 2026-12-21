"""Entrenamiento y validacion con los datos ampliados (fotos de la web y generadores recientes).

Cuatro grupos de imagenes, cada uno con sus condiciones de entrenamiento:
  - tiny: Tiny-GenImage train (reales de ImageNet y siete generadores de 2022-2023);
  - mod:  reales actuales de Unsplash y COCO (modernas.py);
  - oi:   reales de Open Images (Flickr, CC BY 2.0) y mas fotos de Unsplash Lite (unsplash2);
  - nf:   falsas recientes (Rapidata: unos 60 modelos de 2024-2026; Midjourney 6; DALL-E 3).

Las falsas recientes llegan casi todas en WEBP, asi que nunca se entrenan tal cual
(seria un atajo de formato): solo con doble JPEG, reducidas y con la cadena web,
que tambien se aplica a las reales.

Reparto de las falsas recientes por familia de generador:
  - FAMILIAS_PRUEBA: solo para la prueba final (nunca se ven ni se usan para elegir);
  - FAMILIAS_VAL: solo para validar (generadores recientes no vistos);
  - el resto: 75 % entrenamiento, 12,5 % validacion y 12,5 % prueba, por imagen.
Las reales de Open Images se reparten 70/15/15 por imagen.

La validacion mantiene los 21 pares de generadores de Tiny-GenImage (los dos del
par no se ven) y anade las demas medidas; ver BancoAmpliado.validar.
"""
from __future__ import annotations

import hashlib
import itertools
import re

import numpy as np
import pandas as pd
import torch

from . import busqueda as B, extractores, modernas as M, sonda
from .datos import RAIZ, REAL

DIR_NF = RAIZ / "data" / "falsas_modernas"
DIR_OI = RAIZ / "data" / "reales_modernas" / "Real" / "openimages"
DIRS_OI = [DIR_OI, RAIZ / "data" / "reales_modernas" / "Real" / "unsplash2"]

FAMILIAS = [("flux", r"flux"), ("imagen", r"imagen"), ("gpt_image", r"gpt image"), ("dalle", r"dall-e"),
            ("midjourney", r"midjourney"), ("nano_banana", r"nano.?banana"), ("qwen", r"qwen"),
            ("seedream", r"seedream"), ("grok", r"grok"), ("ideogram", r"ideogram"), ("recraft", r"recraft"),
            ("hunyuan", r"hunyuan"), ("hidream", r"hidream"), ("sd", r"stable diffusion"), ("reve", r"reve"),
            ("luma", r"luma"), ("wan", r"\bwan\b"), ("kling", r"kling"), ("mai", r"\bmai"), ("ernie", r"ernie"),
            ("pruna", r"pruna"), ("minimax", r"minimax"), ("fibo", r"fibo"), ("muse", r"muse"),
            ("sensenova", r"sensenova")]
FAMILIAS_PRUEBA = {"grok", "seedream", "reve", "hunyuan"}
FAMILIAS_VAL = {"ideogram", "recraft", "wan", "luma", "kling"}

# condiciones de entrenamiento por grupo ("perturbacion@recompresion"; 0 = archivo tal cual)
CONDS = {"tiny": "0|fi+90|mitad@0|web2@0", "mod": "0|fi+90|mitad@0|web2@0",
         "oi": "0|fi+90|mitad@0|web2@0", "nf": "fi+90|mitad@fi+90|web2@0"}
# condiciones de evaluacion: nombre -> condicion de cada grupo
EVAL = {"doble": {"tiny": "fi+90", "mod": "fi+90", "oi": "fi+90", "nf": "fi+90"},
        "web": {"tiny": "web1@0", "mod": "web1@0", "oi": "web1@0", "nf": "web1@0"},
        "mitad": {"tiny": "mitad@0", "mod": "mitad@0", "oi": "mitad@0", "nf": "mitad@fi+90"}}


def familia(modelo: str) -> str:
    m = modelo.lower()
    for f, patron in FAMILIAS:
        if re.search(patron, m):
            return f
    return "otros"


def _parte(clave: str, cortes=(75, 87.5)) -> str:
    h = int(hashlib.md5(clave.encode()).hexdigest(), 16) % 1000 / 10
    return "train" if h < cortes[0] else ("val" if h < cortes[1] else "prueba")


def indice_nf() -> pd.DataFrame:
    partes = [pd.read_csv(p) for p in (DIR_NF / "indice.csv", DIR_NF / "indice_mj_dalle.csv") if p.exists()]
    df = pd.concat(partes, ignore_index=True).drop_duplicates("sha256")
    df["ruta"] = df.ruta.map(lambda r: str(DIR_NF / r))
    df["familia"] = df.modelo.map(familia)
    df["parte"] = [("prueba" if f in FAMILIAS_PRUEBA else "val" if f in FAMILIAS_VAL else _parte(h))
                   for f, h in zip(df.familia, df.sha256)]
    df["generador"], df["etiqueta"] = df.modelo, 1
    return df.sort_values("ruta").reset_index(drop=True)


def indice_oi() -> pd.DataFrame:
    """Reales actuales adicionales: Open Images y, si estan, mas fotos de Unsplash (unsplash2)."""
    rutas = []
    for d in DIRS_OI:  # unsplash2 solo cuando su descarga ha terminado (marca _completo)
        if d != DIR_OI and not (d / "_completo").exists():
            continue
        rutas += sorted(p for p in d.glob("*.jpg") if p.stat().st_size > 5000)
    fuente = ["openimages" if p.parent == DIR_OI else "unsplash" for p in rutas]
    return pd.DataFrame({"ruta": [str(p) for p in rutas], "fuente": fuente,
                         "parte": [_parte(p.name, (70, 85)) for p in rutas], "generador": REAL, "etiqueta": 0})


def _cond(c: str):
    return B._condiciones(c)[0]


class BancoAmpliado:
    def __init__(self, banco: B.Banco, nf: pd.DataFrame | None = None, oi: pd.DataFrame | None = None,
                 semilla: int = 0):
        self.b = banco
        self.bm = M.BancoModerno(banco)
        self.df = {"tiny": banco.train, "mod": self.bm.mod,
                   "oi": oi if oi is not None else indice_oi(), "nf": nf if nf is not None else indice_nf()}
        rng = np.random.default_rng(semilla)
        oi_p = self.df["oi"].parte.to_numpy()
        nf_p = self.df["nf"].parte.to_numpy()
        self.oi_ent = rng.permutation(np.flatnonzero(oi_p == "train"))
        self.oi_val = np.flatnonzero(oi_p == "val")
        self.nf_ent = rng.permutation(np.flatnonzero(nf_p == "train"))
        nf_val = np.flatnonzero(nf_p == "val")
        nuevas = self.df["nf"].familia.isin(FAMILIAS_VAL).to_numpy()
        self.nf_val_vistas = nf_val[~nuevas[nf_val]]
        self.nf_val_nuevas = nf_val[nuevas[nf_val]]
        self._memo = {}

    # -------------------------------------------------------------- rasgos
    def matriz(self, rasgo: str, grupo: str, cond: str) -> np.ndarray:
        clave = (rasgo, grupo, cond)
        if clave not in self._memo:
            pe, jp = _cond(cond)
            if grupo == "tiny":
                X = self.b.matriz(rasgo, "train", pe, jp)
            else:
                X = self.b._matriz_df(rasgo, self.df[grupo], pe, jp)
            self._memo[clave] = np.asarray(X, dtype=np.float32)
        return self._memo[clave]

    def requisitos(self) -> list[tuple[str, str, str]]:
        """(grupo, perturbacion, recompresion) de todos los rasgos que hacen falta."""
        req = set()
        for g, cs in CONDS.items():
            for c in cs.split("|"):
                req.add((g, c))
        for ev in EVAL.values():
            for g, c in ev.items():
                req.add((g, c))
        return sorted(((g, *_cond(c)) for g, c in req), key=lambda t: (t[0], t[1], str(t[2])))

    # ---------------------------------------------------------- validacion
    def validar(self, miembros, frac_mod: float = 0.25, frac_oi: float = 0.25, usar_nf: bool = True,
                umbrales=(0.3,), conds: dict | None = None, pares_max: int | None = None) -> dict:
        """21 pares de Tiny-GenImage. En cada par se entrena con:
          - falsas: los otros cinco generadores de Tiny-GenImage y, si usar_nf, las falsas
            recientes de entrenamiento;
          - reales: tantas como falsas, frac_mod de Unsplash/COCO, frac_oi de Open Images y
            el resto de ImageNet.
        y se mide, en cada condicion de EVAL:
          - acc_tiny: reales de ImageNet de validacion frente a los dos generadores del par;
          - acc_mod: reales actuales de validacion (Unsplash, COCO y Open Images) frente a esos dos;
          - acc_nf_vistas / acc_nf_nuevas: reales actuales frente a falsas recientes de validacion
            de familias vistas o de FAMILIAS_VAL (nunca vistas);
        ademas acc_tiny_orig con los archivos tal cual. puntuacion = media de todo.
        """
        conds = conds or CONDS
        b, gens = self.b, self.b.gens
        pares = list(itertools.combinations(gens, 2))
        if pares_max and pares_max < len(pares):  # submuestra fija y repartida (busquedas rapidas)
            pares = [pares[i] for i in np.linspace(0, len(pares) - 1, pares_max).round().astype(int)]
        # orden de las filas de entrenamiento: grupo y condicion
        bloques, off = {}, 0
        for g in ("tiny", "mod", "oi", "nf"):
            if g == "nf" and not usar_nf:
                continue
            for c in conds[g].split("|"):
                bloques[(g, c)] = off
                off += len(self.df[g])
        idxs = []
        nf_tr = self.nf_ent if usar_nf else np.array([], dtype=int)
        for a, c2 in pares:
            ft = np.concatenate([b.idx_gen[g] for g in gens if g not in (a, c2)])
            F = len(ft) + len(nf_tr)
            k_mod = min(int(round(frac_mod * F)), len(self.bm.mod_ent))
            k_oi = min(int(round(frac_oi * F)), len(self.oi_ent))
            k_in = min(F - k_mod - k_oi, len(b.reales_ent))
            sobra = F - k_mod - k_oi - k_in  # sin repetir reales de ImageNet: el resto, a las actuales
            k_oi += min(sobra, len(self.oi_ent) - k_oi)
            k_mod = min(F - k_in - k_oi, len(self.bm.mod_ent))
            reales_in = b.reales_ent[:k_in]
            filas, ys = [], []
            for (g, c), o in bloques.items():
                if g == "tiny":
                    sel = [(reales_in, 0), (ft, 1)]
                elif g == "mod":
                    sel = [(self.bm.mod_ent[:k_mod], 0)]
                elif g == "oi":
                    sel = [(self.oi_ent[:k_oi], 0)]
                else:
                    sel = [(nf_tr, 1)]
                for ix, yv in sel:
                    filas.append(ix + o)
                    ys.append(np.full(len(ix), yv, np.float32))
            idxs.append((np.concatenate(filas), np.concatenate(ys)))
        # filas de evaluacion (las mismas para todos los pares)
        ev_grupos = {"tiny": np.r_[b.reales_val, np.concatenate([b.idx_gen[g] for g in gens])],
                     "mod": self.bm.mod_val, "oi": self.oi_val,
                     "nf": np.r_[self.nf_val_vistas, self.nf_val_nuevas]}
        evals = dict(EVAL, orig={"tiny": "0", "mod": "0", "oi": "0", "nf": "fi+90"})
        probs = {e: [] for e in evals}
        for r, cab in miembros:
            X = np.concatenate([self.matriz(r, g, c) for (g, c) in bloques])
            Xe = {e: torch.as_tensor(np.concatenate([self.matriz(r, g, ec[g])[ev_grupos[g]] for g in ev_grupos]),
                                     device=sonda.DISP) for e, ec in evals.items()}
            pr = {e: [] for e in evals}
            n_max = max(len(ix) for ix, _ in idxs)
            por_lote = max(1, int(1.0e9 / (n_max * X.shape[1] * 4)))
            for i in range(0, len(pares), por_lote):
                bloque = range(i, min(i + por_lote, len(pares)))
                n = min(len(idxs[j][0]) for j in bloque)  # mismo tamano en todos los pares
                Xk = torch.stack([torch.as_tensor(X[idxs[j][0][:n]]) for j in bloque]).to(sonda.DISP)
                Yk = torch.stack([torch.as_tensor(idxs[j][1][:n]) for j in bloque]).to(sonda.DISP)
                pred = sonda.logistica_lote(Xk, Yk, cab.get("C", 1.0), cab.get("max_iter", 100))
                del Xk
                for q, j in enumerate(bloque):
                    for e in evals:
                        pr[e].append(pred(Xe[e], q).cpu().numpy())
                del pred
                torch.cuda.empty_cache()
            for e in evals:
                probs[e].append(np.stack(pr[e]))
            del Xe
        probs = {e: np.mean(v, 0) for e, v in probs.items()}
        self.ultimas = (probs, pares, ev_grupos)  # para analisis por tamano
        return {u: self._puntuar(probs, pares, ev_grupos, u) for u in umbrales}

    def _puntuar(self, probs, pares, ev_grupos, u):
        b, gens = self.b, self.b.gens
        nr = len(b.reales_val)
        pos_gen, o = {}, nr
        for g in gens:
            pos_gen[g] = np.arange(o, o + len(b.idx_gen[g]))
            o += len(b.idx_gen[g])
        o_mod = len(ev_grupos["tiny"])
        o_oi = o_mod + len(ev_grupos["mod"])
        o_nf = o_oi + len(ev_grupos["oi"])
        n_vis = len(self.nf_val_vistas)
        orden = np.random.default_rng(0).permutation(o_nf - o_mod)  # mezcla fija de las reales actuales
        s = {}
        for e, P in probs.items():
            acc_t, acc_m, acc_v, acc_n, ok_r, ok_m = [], [], [], [], [], []
            for i, (a, c) in enumerate(pares):
                p = P[i]
                p_in = p[:nr]
                p_mod = p[o_mod:o_nf][orden]  # Unsplash, COCO y Open Images
                for g in (a, c):
                    pf = p[pos_gen[g]]
                    acc_t.append(B._metricas(p_in, pf, u)[0])
                    acc_m.append(B._metricas(p_mod, pf, u)[0])
                acc_v.append(B._metricas(p_mod, p[o_nf:o_nf + n_vis], u)[0])
                acc_n.append(B._metricas(p_mod, p[o_nf + n_vis:], u)[0])
                ok_r.append(np.mean(p_in < u))
                ok_m.append(np.mean(p_mod < u))
            s[f"{e}_tiny"] = float(np.mean(acc_t))
            s[f"{e}_mod"] = float(np.mean(acc_m))
            if e != "orig":
                s[f"{e}_nf_vistas"] = float(np.mean(acc_v))
                s[f"{e}_nf_nuevas"] = float(np.mean(acc_n))
            s[f"{e}_reales_mod_bien"] = float(np.mean(ok_m))
        claves = [k for k in s if not k.endswith("_bien")]
        s["puntuacion"] = float(np.mean([s[k] for k in claves]))
        return s


def reparto_reales(F: int, frac_mod: float, frac_oi: float, n_in: int, n_mod: int, n_oi: int):
    """Cuantas reales de cada fuente para F falsas (1:1), sin repetir imagenes de ImageNet."""
    k_mod = min(int(round(frac_mod * F)), n_mod)
    k_oi = min(int(round(frac_oi * F)), n_oi)
    k_in = min(F - k_mod - k_oi, n_in)
    k_oi += min(F - k_mod - k_oi - k_in, n_oi - k_oi)
    k_mod = min(F - k_in - k_oi, n_mod)
    return k_in, k_mod, k_oi


def datos_entrenamiento(ba: BancoAmpliado, rasgo: str, conds: dict, tiny_reales, tiny_falsas, mod, oi, nf):
    """Matriz y etiquetas: cada grupo con sus condiciones (indices de fila de cada grupo)."""
    Xs, ys = [], []
    for g, partes in (("tiny", [(tiny_reales, 0), (tiny_falsas, 1)]), ("mod", [(mod, 0)]),
                      ("oi", [(oi, 0)]), ("nf", [(nf, 1)])):
        for c in conds[g].split("|"):
            M = None
            for ix, yv in partes:
                if len(ix) == 0:
                    continue
                M = ba.matriz(rasgo, g, c) if M is None else M
                Xs.append(M[ix])
                ys.append(np.full(len(ix), yv, np.float32))
    return np.concatenate(Xs), np.concatenate(ys)
