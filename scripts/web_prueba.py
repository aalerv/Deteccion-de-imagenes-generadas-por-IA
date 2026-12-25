"""Prueba del modelo de la app con imagenes de la web (24-dic), sin entrenar ni ajustar nada.

Pasos:
  hashes   dHash de todas las imagenes ya usadas (entrenamiento, validacion, tests, OpenFake)
  elegir   eleccion al azar (semilla 0) de candidatas de pruebas_web/candidatos.csv, descarga tal como la sirve
           Wikimedia (miniatura de un ancho estandar al azar o el original), quita duplicados y excluidas
           a mano por contenido, y cierra la lista en pruebas_web/origen.csv ANTES de ver predicciones
  evaluar  pasa la lista por la API real (http://127.0.0.1:8000/detectar) y guarda resultados/web_prueba.csv
  informe  F1, exactitud, reales y falsas bien, dudosas, errores con seguridad, IC 95 % (bootstrap) y desgloses

    python scripts/web_prueba.py hashes
    python scripts/web_prueba.py elegir
    python scripts/web_prueba.py evaluar
    python scripts/web_prueba.py informe
"""
import hashlib
import io
import random
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote

import numpy as np
import pandas as pd
import requests
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from duplicados_test_nuevo import dhash, hamming_min, hashes  # noqa: E402

SAL = RAIZ / "pruebas_web"
N_POR_CLASE = 30  # Commons: se sumo al final, cuando volvio a permitir descargas
TOPE_GEN = 10                      # como mucho 10 imagenes de un mismo generador
ANCHOS = [250, 330, 500, 960, 1280, None]  # anchos de miniatura estandar de Wikimedia; None = original
UA = {"User-Agent": "DeteccionIA-prueba/1.0 (evaluacion academica; python-requests)"}
# Excluidas a mano por contenido o etiqueta, antes de ver ninguna prediccion (titulo -> motivo)
EXCLUIDAS = {}


def cmd_hashes():
    rutas = []
    for d in ["data/imagenes", "data/reales_modernas", "data/reales_variadas", "data/falsas_modernas",
              "data/test_nuevo", "eval_modernos/datos"]:
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.JPG", "*.PNG"):
            rutas += [str(p) for p in (RAIZ / d).rglob(ext)]
    rutas = sorted(set(rutas))
    print(len(rutas), "imagenes de referencia", flush=True)
    h = hashes(rutas)
    np.save(SAL / "ref_hashes.npy", h)


def url_miniatura(url, ancho_orig, ancho):
    if ancho is None or ancho >= ancho_orig:
        return url, ancho_orig
    base, nombre = url.rsplit("/", 1)
    pre = "https://upload.wikimedia.org/wikipedia/commons/"
    return pre + "thumb/" + base[len(pre):] + "/" + nombre + f"/{ancho}px-{nombre}", ancho


def orden_estratificado(d, clave, rng, tope=None):
    """Orden fijo de candidatas: ronda por estratos (generador o tipo) en orden aleatorio."""
    grupos = {k: list(g.sample(frac=1, random_state=rng.integers(1 << 31)).index) for k, g in d.groupby(clave)}
    claves = sorted(grupos); rng.shuffle(claves)
    orden, ronda = [], 0
    while any(grupos.values()):
        for k in claves:
            if grupos[k] and (tope is None or ronda < tope):
                orden.append(grupos[k].pop(0))
            elif tope is not None and ronda >= tope:
                grupos[k] = []
        ronda += 1
    return orden


def cmd_elegir():
    c = pd.read_csv(SAL / "candidatos.csv")
    c["fuente"] = c["fuente"].fillna("commons") if "fuente" in c else "commons"
    rng = np.random.default_rng(0)
    ref = np.load(SAL / "ref_hashes.npy")
    filas = []
    for clase, clave in [("ia", "generador"), ("real", ["tipo", "fuente"])]:
        d = c[c.clase == clase]
        orden = orden_estratificado(d, clave, rng, TOPE_GEN if clase == "ia" else None)
        k = 0
        for i in orden:
            if k >= N_POR_CLASE:
                break
            f = d.loc[i]
            if f.titulo in EXCLUIDAS:
                filas.append({**f, "estado": "excluida: " + EXCLUIDAS[f.titulo]}); continue
            ancho = ANCHOS[int(hashlib.sha1(f.titulo.encode()).hexdigest(), 16) % len(ANCHOS)]  # fijo por archivo
            if "wikimedia.org" in f.url_original:
                url, _ = url_miniatura(f.url_original.split("?")[0], int(f.ancho), ancho)
            else:  # Flickr: el tamano que sirve la web
                url = f.url_original
            nombre = hashlib.sha1(f.titulo.encode()).hexdigest()[:12] + Path(unquote(url)).suffix.lower()
            dest = SAL / clase / nombre
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                if not dest.exists():
                    for intento in range(4):
                        time.sleep(4)
                        r = requests.get(url, headers=UA, timeout=60)
                        if r.status_code == 429:
                            time.sleep(120 * (intento + 1)); continue
                        break
                    r.raise_for_status()
                    dest.write_bytes(r.content)
                im = Image.open(dest); im.load()
                w, h, fmt = im.size[0], im.size[1], im.format
            except Exception as e:
                dest.unlink(missing_ok=True)
                filas.append({**f, "estado": f"fallo descarga: {e}"[:120]}); continue
            dist = int(hamming_min(np.array([dhash(str(dest))], dtype=np.int64).view(np.uint64), ref)[0])
            if dist <= 6:
                filas.append({**f, "archivo": f"{clase}/{nombre}", "dist_ref": dist, "estado": "duplicada"}); continue
            filas.append({**f, "archivo": f"{clase}/{nombre}", "url": url, "ancho_descarga": w, "alto_descarga": h,
                          "formato": fmt, "bytes": dest.stat().st_size, "dist_ref": dist, "estado": "ok"})
            k += 1
            print(clase, k, f.titulo[:60], flush=True)
    o = pd.DataFrame(filas)
    o.to_csv(SAL / "origen_commons.csv", index=False)
    print(o.groupby(["clase", "estado"]).size())


CUOTAS = {"rapidata": 25, "nanobanana": 25, "gpt": 25, "seedream45": 25,
          "food101": 17, "mascotas": 17, "coches": 16, "wider": 17, "nasa": 11, "loc": 11, "aic": 11}
# Version del generador vista en el entrenamiento (todas las familias lo estan: Imagen, Seedream, Flux, HiDream,
# Recraft, Nano Banana y GPT Image aparecen en las falsas de 2024-2026 de Rapidata del entrenamiento)
VERSION_VISTA = {"seedream-3": False, "hidream": False, "recraft-v3": False}


def cmd_elegir2():
    """Lista cerrada desde pruebas_web/pool.csv: orden aleatorio fijo (semilla 0) por fuente, ronda por generador
    dentro de cada fuente, se salta lo que esta a distancia <= 6 de una imagen ya usada."""
    d = pd.read_csv(SAL / "pool.csv")
    ref = np.load(SAL / "ref_hashes.npy")
    rng = np.random.default_rng(0)
    filas, elegidas = [], []
    for fuente, cuota in CUOTAS.items():
        g = d[d.fuente == fuente].copy()
        g["generador"] = g["generador"].fillna("")
        orden = orden_estratificado(g, "generador", rng)
        k = 0
        for i in orden:
            f = g.loc[i].to_dict()
            if k >= cuota:
                break
            if f["archivo"] in EXCLUIDAS:
                filas.append({**f, "estado": "excluida: " + EXCLUIDAS[f["archivo"]]}); continue
            h = np.array([dhash(str(SAL / f["archivo"]))], dtype=np.int64).view(np.uint64)
            dist = int(hamming_min(h, ref)[0])
            if elegidas and int(hamming_min(h, np.array(elegidas, dtype=np.uint64))[0]) <= 6:
                filas.append({**f, "dist_ref": dist, "estado": "repetida en la muestra"}); continue
            gen = str(f["generador"]).lower()
            vista = "" if f["clase"] == "real" else ("no" if any(gen.startswith(k2) for k2 in VERSION_VISTA) else "si")
            filas.append({**f, "dist_ref": dist, "version_vista": vista, "estado": "duplicada" if dist <= 6 else "ok"})
            if dist > 6:
                k += 1; elegidas.append(int(h[0]))
        print(fuente, k, "de", cuota, flush=True)
    o = pd.DataFrame(filas)
    o.to_csv(SAL / "origen.csv", index=False)
    print(o.groupby(["clase", "estado"]).size())


def cmd_evaluar(url="http://127.0.0.1:8000/detectar", salida="web_prueba.csv"):
    """Con otra url y salida sirve para medir otro modelo (p. ej. la API con DETECTOR_MODELO en el puerto 8001)."""
    o = pd.read_csv(SAL / "origen.csv")
    o = o[o.estado == "ok"]
    res = []
    for _, f in o.iterrows():
        ruta = SAL / f.archivo
        t = time.time()
        r = requests.post(url, files={"archivo": (ruta.name, ruta.read_bytes())}, timeout=120)
        j = r.json()
        res.append({"archivo": f.archivo, "clase": f.clase, "tipo": f.tipo, "generador": f.generador, "fuente": f.fuente,
                    "veredicto": j.get("veredicto"), "puntuacion": j.get("puntuacion"),
                    "probabilidad_ia": j.get("probabilidad_ia"), "segundos": round(time.time() - t, 3)})
    pd.DataFrame(res).to_csv(RAIZ / "resultados" / salida, index=False)
    print(pd.DataFrame(res).groupby(["clase", "veredicto"]).size())


def _met(y, s, u):
    p = s >= u
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    f1 = 2 * tp / max(1, 2 * tp + fp + fn)
    rb = (~p[y == 0]).mean(); fb = p[y == 1].mean()
    return f1, 0.5 * (rb + fb), rb, fb


def cmd_informe():
    sys.path.insert(0, str(RAIZ / "src"))
    import json
    u = json.load(open(RAIZ / "resultados" / "f1_eleccion.json"))
    um, (lo, hi) = u["umbral"], u["franja"]
    d = pd.read_csv(RAIZ / "resultados" / "web_prueba.csv").merge(
        pd.read_csv(SAL / "origen.csv")[["archivo", "ancho", "alto", "formato", "bytes", "url", "licencia",
                                         "version_vista"]], on="archivo")
    y = (d.clase == "ia").to_numpy().astype(int); s = d.puntuacion.to_numpy()
    f1, acc, rb, fb = _met(y, s, um)
    rng = np.random.default_rng(0); bs = []
    ir, ii = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    for _ in range(2000):
        k = np.concatenate([rng.choice(ir, len(ir)), rng.choice(ii, len(ii))])
        bs.append(_met(y[k], s[k], um))
    ic = np.percentile(np.array(bs), [2.5, 97.5], axis=0)
    dud = (s >= lo) & (s < hi)
    lineas = [f"n reales {len(ir)}, n IA {len(ii)}, umbral {um}, franja [{lo}, {hi})",
              f"F1 {f1:.3f} (IC 95 % {ic[0,0]:.3f}-{ic[1,0]:.3f})",
              f"exactitud equilibrada {acc:.3f} ({ic[0,1]:.3f}-{ic[1,1]:.3f})",
              f"reales bien {rb:.3f} ({ic[0,2]:.3f}-{ic[1,2]:.3f}); IA bien {fb:.3f} ({ic[0,3]:.3f}-{ic[1,3]:.3f})",
              f"dudosas: reales {dud[y==0].mean():.3f}, IA {dud[y==1].mean():.3f}",
              f"errores con seguridad: reales tomadas por IA {((s >= hi) & (y == 0)).sum() / len(ir):.3f}, "
              f"IA tomadas por reales {((s < lo) & (y == 1)).sum() / len(ii):.3f}",
              f"tiempo medio por peticion {d.segundos.mean():.3f} s"]
    d["acierto"] = (s >= um).astype(int) == y
    d["dudosa"] = dud
    d["lado"] = pd.cut(d[["ancho", "alto"]].max(1), [0, 400, 800, 1300, 100000],
                       labels=["<=400", "401-800", "801-1300", ">1300"])
    for col in ["fuente", "tipo", "generador", "version_vista", "lado", "formato"]:
        g = d[d[col].notna() & (d[col] != "")].groupby(["clase", col], observed=True).agg(
            n=("acierto", "size"), aciertos=("acierto", "mean"), dudosas=("dudosa", "mean"))
        lineas += ["", f"por {col}:", g.round(3).to_string()]
    (RAIZ / "resultados" / "web_prueba_informe.txt").write_text("\n".join(lineas), encoding="utf-8")
    d.to_csv(RAIZ / "resultados" / "web_prueba.csv", index=False)
    print("\n".join(lineas))
    print("\nfallos:")
    print(d[~d.acierto][["archivo", "clase", "fuente", "tipo", "generador", "puntuacion", "ancho", "alto", "formato"]]
          .to_string())


if __name__ == "__main__":
    {"hashes": cmd_hashes, "elegir": cmd_elegir, "elegir2": cmd_elegir2, "evaluar": cmd_evaluar,
     "informe": cmd_informe}[sys.argv[1]](*sys.argv[2:])
