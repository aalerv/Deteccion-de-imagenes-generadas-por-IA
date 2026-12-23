"""Busqueda de detectores con validacion anidada que solo usa la particion train.

Validacion (nunca toca la particion test):
  Las reales de train se dividen una vez, con semilla fija, en 12.000 para
  entrenar y 2.000 para validar. Para cada par de generadores {A, B} se entrena
  con los otros cinco (y tantas reales como falsas) y se valida con las falsas
  de train de A y de B frente a las 2.000 reales de validacion.
  - La puntuacion del pliegue externo "sin_X" es la media de las validaciones
    en las que X no se uso ni para entrenar ni para validar: entrenamientos sin
    {X, V}, validados en V, para los seis V restantes. Asi la configuracion de
    cada pliegue se elige sin ver nunca el generador que luego se evalua.
  - La puntuacion global es la media de las 42 validaciones; solo se usa para
    elegir el modelo final de la app, que se entrena con los siete generadores.

Descripcion de rasgos: partes separadas por "+", cada una "extractor:seleccion".
  seleccion: "final" (embedding final), "cN" (token de clase de la capa N),
  "pN" (media de parches de la capa N), "cpN" (ambos), "cN-M" (clase de las
  capas N a M concatenadas), "cN-Mm" (media de esas capas). Tambien
  "frecuencia" (espectro radial). Las capas se cuentan desde 0 sobre las guardadas.
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from . import extractores, metricas, rasgos as rasgos_fijos, sonda
from .datos import RAIZ, REAL, particiones

REGISTRO = RAIZ / "resultados" / "busqueda_validacion.csv"
JPEG_DOBLE = "fi+90"  # criterio de entrenamiento y validacion (ver extractores.aplicar_jpeg)
# Mezcla: cada imagen de entrenamiento entra dos veces, tal cual y con doble JPEG,
# para que el detector no dependa de si las falsas llegan sin comprimir o comprimidas.
MEZCLA = "0|" + JPEG_DOBLE


def _jpeg(c: str):
    return None if c in ("0", "", "None") else (int(c) if c.isdigit() else c)


def _condiciones(jpeg) -> list[tuple[str, object]]:
    """Condiciones de los rasgos de entrenamiento como (perturbacion, recompresion previa).

    "0|fi+90" = archivos tal cual y doble JPEG; "mitad@0" = reducida a la mitad;
    "mitad@fi+90" = doble JPEG y despues reducida.
    """
    if jpeg is None:
        return [("original", None)]
    conds = []
    for c in str(jpeg).split("|"):
        pert, _, jp = c.rpartition("@")
        conds.append((pert or "original", _jpeg(jp)))
    return conds


# Condiciones de la tabla de robustez en validacion: (perturbacion, recompresion previa).
# Con "fi+..." las falsas llevan antes un JPEG como el de las reales, para no medir el formato.
ROBUSTEZ = {
    "original": ("original", None),
    "doble_jpeg": ("original", JPEG_DOBLE),
    "jpeg90": ("jpeg90", JPEG_DOBLE),
    "jpeg75": ("jpeg75", JPEG_DOBLE),
    "jpeg50": ("jpeg50", JPEG_DOBLE),
    "webp80": ("webp80", "fi+90"),
    "avif60": ("avif60", "fi+90"),
    "heic60": ("heic60", "fi+90"),
    "mitad": ("mitad", None),
    "cuarto": ("cuarto", None),
    "recorte": ("recorte", None),
    "desenfoque": ("desenfoque", None),
}


class Banco:
    """Indice, particiones de validacion y rasgos en memoria."""

    def __init__(self, indice: pd.DataFrame, cfg: dict):
        self.cfg = cfg
        self.gens = list(cfg["datos"]["generadores"])
        self.indice = indice
        self.train = indice[indice.particion == "train"].reset_index(drop=True)
        self.test = indice[indice.particion == "test"].reset_index(drop=True)
        rng = np.random.default_rng(cfg["semilla"])
        reales = np.flatnonzero((self.train.generador == REAL).to_numpy())
        reales = reales[rng.permutation(len(reales))]
        self.reales_val, self.reales_ent = reales[:2000], reales[2000:]
        self.idx_gen = {g: np.flatnonzero((self.train.generador == g).to_numpy()) for g in self.gens}
        self._memo: dict = {}
        self._redes: dict = {}

    # ---------------------------------------------------------------- rasgos
    def _parte(self, parte: str, conjunto: str, perturbacion: str, jpeg: int | None) -> np.ndarray:
        if perturbacion == "doble_jpeg":
            # prueba sin atajo de formato: falsas comprimidas antes con calidades
            # como las de las reales y despues todo en JPEG 90, igual que el entrenamiento
            perturbacion, jpeg = "original", JPEG_DOBLE
        clave = (parte, conjunto, perturbacion, jpeg)
        if clave in self._memo:
            return self._memo[clave]
        df = self.train if conjunto == "train" else self.test
        if parte == "frecuencia":
            X = rasgos_fijos.rasgos_frecuencia(df, perturbacion, self.cfg, jpeg)
        else:
            ext, sel = parte.split(":")
            clave_red = (ext, conjunto, perturbacion, jpeg)
            if clave_red not in self._redes:
                # se lee entero a memoria una vez: indexar capas sobre el archivo
                # mapeado obliga a recorrerlo completo en cada seleccion
                capas, final = extractores.rasgos(df, ext, perturbacion, jpeg)
                self._redes[clave_red] = (None if capas is None else np.array(capas), np.array(final))
            capas, final = self._redes[clave_red]
            X = extractores.seleccionar(capas, final, sel)
        X = np.ascontiguousarray(X, dtype=np.float32)
        self._memo[clave] = X
        return X

    def matriz(self, rasgo: str, conjunto: str = "train", perturbacion: str = "original",
               jpeg: int | None = None) -> np.ndarray:
        partes = [self._parte(p, conjunto, perturbacion, jpeg) for p in rasgo.split("+")]
        return partes[0] if len(partes) == 1 else np.concatenate(partes, 1)

    def entrenamiento(self, rasgo: str, idx: np.ndarray, y: np.ndarray, jpeg=None):
        """Rasgos y etiquetas de entrenamiento; con mezcla, cada imagen en cada condicion."""
        conds = _condiciones(jpeg)
        X = np.concatenate([self.matriz(rasgo, "train", pe, c)[idx] for pe, c in conds])
        return X, np.tile(y, len(conds))

    def olvidar(self, redes: bool = False):
        self._memo.clear()
        if redes:
            self._redes.clear()

    # ------------------------------------------------------------ validacion
    def validar(self, miembros: list[tuple[str, dict]], jpeg: int | None = None,
                jpeg_eval: int | None = None, umbrales: list[float] | None = None) -> dict:
        """Validacion anidada de un detector (o media de probabilidades de varios).

        jpeg_eval: valida con las imagenes recomprimidas en JPEG con esa calidad
        (reales y falsas por igual). Si el detector solo distingue por el formato,
        al comprimir las falsas su exactitud se hunde.
        umbrales: si se da, devuelve {umbral: puntuaciones} con las mismas probabilidades.
        """
        gens = self.gens
        pares = list(itertools.combinations(gens, 2))
        idxs, evals = [], []
        for a, b in pares:
            ajuste = [g for g in gens if g not in (a, b)]
            falsas = np.concatenate([self.idx_gen[g] for g in ajuste])
            reales = self.reales_ent[:len(falsas)]
            idxs.append(np.r_[reales, falsas])
            evals.append(np.r_[self.reales_val, self.idx_gen[a], self.idx_gen[b]])
        y = np.r_[np.zeros(len(idxs[0]) // 2), np.ones(len(idxs[0]) // 2)]
        probs = np.zeros((len(miembros), len(pares), len(evals[0])), dtype=np.float32)
        conds = _condiciones(jpeg)
        n_train = len(self.train)
        # con mezcla, la fila i de la condicion k esta en i + k * n_train
        idxs_m = [np.concatenate([ix + k * n_train for k in range(len(conds))]) for ix in idxs]
        y_m = np.tile(y, len(conds))
        for j, (r, cab) in enumerate(miembros):
            X = np.concatenate([self.matriz(r, "train", pe, c) for pe, c in conds])
            # jpeg_eval = 0: valida con los archivos originales (reales JPEG, falsas PNG);
            # sin jpeg_eval valida en la ultima condicion de entrenamiento
            if jpeg_eval is None:
                Xe = X if len(conds) == 1 else self.matriz(r, "train", *conds[-1])
            else:
                ce = _condiciones(jpeg_eval)[0] if isinstance(jpeg_eval, str) and "@" in jpeg_eval \
                    else ("original", jpeg_eval or None)
                Xe = self.matriz(r, "train", *ce)
            if cab.get("tipo", "logistica") == "logistica":
                probs[j] = _logistica_pares(X, idxs_m, evals, y_m, cab, Xe)
            else:
                for i in range(len(pares)):
                    m = sonda.crear(cab).fit(X[idxs_m[i]], y_m)
                    probs[j, i] = m.predict_proba(Xe[evals[i]])
        probs = probs.mean(0)
        if umbrales is not None:
            return {u: self._puntuar(probs, pares, u) for u in umbrales}
        return self._puntuar(probs, pares, 0.5)

    def robustez(self, miembros: list[tuple[str, dict]], jpeg, condiciones: list[str] | None = None,
                 n_falsas: int = 1000, umbral: float = 0.5) -> pd.DataFrame:
        """Exactitud de validacion en cada condicion de ROBUSTEZ, con el mismo esquema de pares.

        Para abaratar, se valida con las 2.000 reales de validacion y las primeras
        n_falsas falsas de cada generador (rasgos extraidos solo para ese subconjunto).
        """
        condiciones = condiciones or list(ROBUSTEZ)
        gens = self.gens
        sub = np.r_[self.reales_val, np.concatenate([self.idx_gen[g][:n_falsas] for g in gens])]
        pos = {g: len(self.reales_val) + i * n_falsas + np.arange(n_falsas) for i, g in enumerate(gens)}
        nr, ns = len(self.reales_val), len(sub)
        df_sub = self.train.iloc[sub].reset_index(drop=True)
        pares = list(itertools.combinations(gens, 2))
        conds = _condiciones(jpeg)
        n_train = len(self.train)
        idxs, evals = [], []
        for a, b in pares:
            falsas = np.concatenate([self.idx_gen[g] for g in gens if g not in (a, b)])
            ix = np.r_[self.reales_ent[:len(falsas)], falsas]
            idxs.append(np.concatenate([ix + k * n_train for k in range(len(conds))]))
            base = np.r_[np.arange(nr), pos[a], pos[b]]
            evals.append(np.concatenate([base + k * ns for k in range(len(condiciones))]))
        y = np.r_[np.zeros(len(idxs[0]) // (2 * len(conds))), np.ones(len(idxs[0]) // (2 * len(conds)))]
        y = np.tile(y, len(conds))
        probs = []
        for r, cab in miembros:
            X = np.concatenate([self.matriz(r, "train", pe, c) for pe, c in conds])
            Xe = np.concatenate([self._matriz_df(r, df_sub, *ROBUSTEZ[c]) for c in condiciones])
            probs.append(_logistica_pares(X, idxs, evals, y, cab, Xe))
        probs = np.mean(probs, 0)  # pares x (condiciones * (nr + 2 n_falsas))
        filas = []
        largo = nr + 2 * n_falsas
        for k, c in enumerate(condiciones):
            accs, ar, af = [], [], []
            for i, (a, b) in enumerate(pares):
                p = probs[i, k * largo:(k + 1) * largo]
                for pv in (p[nr:nr + n_falsas], p[nr + n_falsas:]):
                    accs.append(_metricas(p[:nr], pv, umbral)[0])
                    ar.append(np.mean(p[:n_falsas] < umbral))
                    af.append(np.mean(pv >= umbral))
            filas.append({"condicion": c, "acc": np.mean(accs), "acc_real": np.mean(ar), "acc_falsa": np.mean(af)})
        return pd.DataFrame(filas)

    def _matriz_df(self, rasgo: str, df: pd.DataFrame, perturbacion: str, jpeg) -> np.ndarray:
        """Rasgos de un subconjunto de imagenes (sin pasar por la cache en memoria del banco)."""
        clave = (rasgo, "sub", len(df), str(df.ruta.iloc[0]) if len(df) else "", str(df.ruta.iloc[-1]) if len(df) else "", perturbacion, jpeg)
        if clave not in self._memo:
            partes = []
            for parte in rasgo.split("+"):
                ext, sel = parte.split(":")
                capas, final = extractores.rasgos(df, ext, perturbacion, jpeg)
                partes.append(extractores.seleccionar(capas, final, sel))
            self._memo[clave] = np.ascontiguousarray(np.concatenate(partes, 1), dtype=np.float32)
        return self._memo[clave]

    def _puntuar(self, probs: np.ndarray, pares: list, umbral: float) -> dict:
        gens = self.gens
        res = {}  # (externo, validado) -> (acc, f1, auc)
        nr = len(self.reales_val)
        for i, (a, b) in enumerate(pares):
            p = probs[i]
            p_real = p[:nr]
            p_a = p[nr:nr + len(self.idx_gen[a])]
            p_b = p[nr + len(self.idx_gen[a]):]
            for ext, val, pv in [(b, a, p_a), (a, b, p_b)]:
                res[(ext, val)] = _metricas(p_real, pv, umbral)
        salida = {"acc": np.mean([v[0] for v in res.values()]),
                  "f1": np.mean([v[1] for v in res.values()]),
                  "auc": np.mean([v[2] for v in res.values()])}
        for g in gens:
            salida[f"acc_sin_{g}"] = np.mean([v[0] for (e, _), v in res.items() if e == g])
        # exactitud en cada generador cuando hace de validacion (para analizar errores)
        for g in gens:
            salida[f"acc_val_{g}"] = np.mean([v[0] for (_, val), v in res.items() if val == g])
        return salida

    # ------------------------------------------------------------------ test
    def evaluar_test(self, miembros: list[tuple[str, dict]], protocolo: str,
                     perturbaciones: list[str], jpeg: int | None = None,
                     por_pliegue: dict[str, list] | None = None,
                     umbral: float | dict[str, float] = 0.5) -> pd.DataFrame:
        """Entrena con el protocolo y evalua una vez en test.

        por_pliegue permite usar otro detector en cada pliegue (eleccion anidada);
        umbral puede ser un diccionario con el umbral de cada pliegue.
        """
        parts = particiones(self.indice, protocolo, self.gens, self.cfg["semilla"])
        pos = pd.Series(np.arange(len(self.train)), index=self.train.ruta)
        tablas = []
        for part in parts:
            mbs = por_pliegue[part.nombre] if por_pliegue else miembros
            idx = pos[part.entrenamiento.ruta].to_numpy()
            y = (self.train.generador.to_numpy()[idx] != REAL).astype(np.float32)
            modelos = [sonda.crear(cab).fit(*self.entrenamiento(r, idx, y, jpeg)) for r, cab in mbs]
            for pert in perturbaciones:
                p = np.mean([m.predict_proba(self.matriz(r, "test", pert))
                             for m, (r, _) in zip(modelos, mbs)], 0)
                u = umbral[part.nombre] if isinstance(umbral, dict) else umbral
                t = metricas.por_generador(self.test, p, part.generadores_vistos, umbral=u)
                t.insert(0, "umbral", u)
                t.insert(0, "perturbacion", pert)
                t.insert(0, "entrenado_con", part.nombre)
                tablas.append(t)
        return pd.concat(tablas, ignore_index=True)


def _logistica_pares(X: np.ndarray, idxs, evals, y, cab: dict, Xe: np.ndarray | None = None) -> np.ndarray:
    """Ajusta las regresiones de todos los pares en lotes que quepan en la GPU."""
    import torch
    Xg = torch.as_tensor(X, device=sonda.DISP)
    Xeg = Xg if Xe is None or Xe is X else torch.as_tensor(Xe, device=sonda.DISP)
    n, d = len(idxs[0]), X.shape[1]
    por_lote = max(1, int(1.2e9 / (n * d * 4)))
    Y = torch.as_tensor(y, dtype=torch.float32, device=sonda.DISP)
    salida = []
    for i in range(0, len(idxs), por_lote):
        bloque = range(i, min(i + por_lote, len(idxs)))
        Xk = torch.stack([Xg[torch.as_tensor(idxs[j], device=sonda.DISP)] for j in bloque])
        pred = sonda.logistica_lote(Xk, Y.expand(len(bloque), -1).contiguous(),
                                    cab.get("C", 1.0), cab.get("max_iter", 100))
        del Xk
        for q, j in enumerate(bloque):
            salida.append(pred(Xeg[torch.as_tensor(evals[j], device=sonda.DISP)], q).cpu().numpy())
        del pred
        torch.cuda.empty_cache()
    return np.stack(salida)


def _metricas(p_real: np.ndarray, p_falsa: np.ndarray, umbral: float = 0.5) -> tuple[float, float, float]:
    n = min(len(p_real), len(p_falsa))
    p_real, p_falsa = p_real[:n], p_falsa[:n]
    y = np.r_[np.zeros(n), np.ones(n)]
    p = np.r_[p_real, p_falsa]
    pred = (p >= umbral).astype(int)
    return float(np.mean(pred == y)), float(f1_score(y, pred, zero_division=0)), float(roc_auc_score(y, p))


def nombre_config(miembros: list[tuple[str, dict]]) -> str:
    return " || ".join(f"{r} [{json.dumps(c, sort_keys=True)}]" for r, c in miembros)


def ya_probado(config: str, jpeg) -> dict | None:
    if not REGISTRO.exists():
        return None
    df = pd.read_csv(REGISTRO)
    s = df[(df.config == config) & (df.jpeg_entrenamiento.fillna(0).astype(str) == str(jpeg or 0))]
    return s.iloc[-1].to_dict() if len(s) else None


def registrar(config: str, jpeg, res: dict, segundos: float, nota: str = ""):
    fila = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "config": config,
            "jpeg_entrenamiento": jpeg or 0, **{k: round(float(v), 4) for k, v in res.items()},
            "segundos": round(segundos, 1), "nota": nota}
    REGISTRO.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([fila])
    if REGISTRO.exists():
        df = pd.concat([pd.read_csv(REGISTRO), df], ignore_index=True)
    df.to_csv(REGISTRO, index=False)


def probar(banco: Banco, miembros: list[tuple[str, dict]], jpeg=None, nota: str = "",
           forzar: bool = False, jpeg_eval=None) -> dict:
    config = nombre_config(miembros) + (f" @validado_jpeg{jpeg_eval}" if jpeg_eval is not None else "")
    if not forzar:
        previo = ya_probado(config, jpeg)
        if previo is not None:
            return previo
    t0 = time.time()
    res = banco.validar(miembros, jpeg, jpeg_eval)
    registrar(config, jpeg, res, time.time() - t0, nota)
    res["config"] = config
    return res
