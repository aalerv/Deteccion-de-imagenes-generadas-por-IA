"""Septima ronda: prueba final nueva (unas 1.000 imagenes, mitad reales y mitad IA), con fuentes que no se han usado
en nada (ni entrenamiento, ni validacion, ni pruebas anteriores). Se cierra antes de predecir y se consulta una
sola vez al final, con el modelo actual y el nuevo.

Fuentes (todas solo para evaluar; no se suben al repositorio):
  So-Fake-OOD v3 (saberzl, CC BY-NC 4.0): publicaciones de redes sociales (Reddit, X, Instagram, Tumblr, Bluesky).
      Reales: la clase REAL. IA: la clase FULL_SYNTHETIC (15 generadores de 2024-2026); las editadas no se usan.
      Cada plataforma y cada generador cuentan como fuente aparte para el tope por fuente.
  CivitAI top SFW (wallstoneai, Apache 2.0): imagenes de la comunidad de CivitAI, julio de 2025.
  KonIQ-10k (CC BY 4.0, imagenes con licencias CC de YFCC100M): fotos de Flickr de todo tipo, 1024x768.

Reutiliza las funciones de scripts/test2000.py con otra carpeta (pruebas_final/) y otra semilla.

    python scripts/septima_prueba.py pool [fuente ...]
    python scripts/septima_prueba.py tipos
    python scripts/septima_prueba.py elegir
    python scripts/septima_prueba.py igualar
    python scripts/septima_prueba.py evaluar <modelo> [url]      # solo al final
    python scripts/septima_prueba.py global <modelo> <umbral>
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import test2000 as T  # noqa: E402

T.SAL = RAIZ / "pruebas_final"
T.POOL = T.SAL / "pool"
T.SEMILLA = 7000
T.N_CLASE = 500
T.TOPE_FUENTE = 150  # como mucho unas 150 por fuente (hay pocas fuentes de reales nuevas)

SOFAKE = "saberzl/So-Fake-OOD"
_ref_original = T.ref_hashes


def ref_hashes():
    """Todo lo usado antes: entrenamiento, validacion y pruebas hasta la quinta, pruebas_web, la prueba de 1.898
    (todo su pool) y los datos de la sexta ronda."""
    extra = [pd.read_csv(RAIZ / "pruebas_web_2000" / "pool_tipos.csv").dhash,
             pd.read_csv(RAIZ / "data" / "sexta" / "pool_tipos.csv").dhash]
    return np.concatenate([_ref_original()] + [e.to_numpy(np.int64).view(np.uint64) for e in extra])


T.ref_hashes = ref_hashes


def f_sofake(archivos=16):
    """Un grupo de filas al azar de cada uno de `archivos` parquet al azar; se quedan REAL y FULL_SYNTHETIC."""
    fs, r = T.fs_hf(), T.rng_de("sofake")
    guardas = {}
    cols = ["image", "id", "label", "source_name", "generator", "post_url", "width", "height"]
    elegidos = sorted(r.sample(range(46), archivos))
    for k in elegidos:
        ruta = f"datasets/{SOFAKE}/data/test_image-{k:05d}-of-00046.parquet"
        ng = T.reintentar(T.num_grupos, fs, ruta)
        gr = r.randrange(ng)
        filas = T.reintentar(lambda: next(T.leer_grupos(fs, ruta, [gr], cols)))
        for x in filas:
            if x["label"] not in ("REAL", "FULL_SYNTHETIC") or not x.get("image"):
                continue
            im = x["image"]
            b = im.get("bytes") if isinstance(im, dict) else im
            if not b:
                continue
            e = T.ext_de(b)
            if not e:
                continue
            if x["label"] == "REAL":
                fuente, clase, gen = f"sofake_{x['source_name'].lower()}", "real", ""
            else:
                fuente, clase, gen = f"sofake_{x['generator'].lower().replace('.', '').replace('-', '')}", "ia", x["generator"]
            if fuente not in guardas:
                guardas[fuente] = T.Guardar(fuente, clase, "So-Fake-OOD v3 (saberzl), CC BY-NC 4.0; solo evaluacion")
            guardas[fuente](b, e, generador=gen, url=str(x.get("post_url") or f"hf://{SOFAKE}/{x['id']}"),
                            fecha="2024-2026", extra=f"{SOFAKE}#{x['id']}")
        print("  sofake archivo", k, "grupo", gr, "listo", flush=True)
    for g in guardas.values():
        g.cerrar()


def f_civitai(n=250):
    g = T.Guardar("civitai", "ia", "CivitAI top SFW (wallstoneai), Apache 2.0; solo evaluacion")
    from huggingface_hub import hf_hub_download
    from huggingface_hub import HfApi
    r = T.rng_de("civitai")
    nombres = sorted(f.path for f in HfApi().list_repo_tree("wallstoneai/civitai-top-sfw-images-with-metadata", "images",
                                                            repo_type="dataset"))
    for nm in r.sample(nombres, n + 30):
        if len(g.filas) >= n:
            break
        i = Path(nm).stem
        url = f"hf://wallstoneai/civitai-top-sfw-images-with-metadata/images/{i}.jpeg"
        if g.ya(generador="civitai (SD/Flux de la comunidad)", url=url, fecha="2025-07"):
            continue
        try:
            p = T.reintentar(hf_hub_download, "wallstoneai/civitai-top-sfw-images-with-metadata", f"images/{i}.jpeg",
                             repo_type="dataset", local_dir=str(T.SAL / "_bajadas"))
        except RuntimeError:
            continue
        b = Path(p).read_bytes()
        Path(p).unlink()
        e = T.ext_de(b)
        if e:
            g(b, e, generador="civitai (SD/Flux de la comunidad)", url=url, fecha="2025-07")
    g.cerrar()


def f_koniq(n=250):
    g = T.Guardar("koniq", "real", "KonIQ-10k (CC BY 4.0; imagenes con licencias CC de YFCC100M); solo evaluacion")
    fs = T.fs_hf()
    z = zipfile.ZipFile(fs.open("datasets/xyliu6/koniq10k-1024x768/koniq10k_1024x768.zip", block_size=2**20))
    nombres = sorted(i.filename for i in z.infolist() if i.filename.lower().endswith((".jpg", ".jpeg")))
    for nm in T.rng_de("koniq").sample(nombres, n):
        url = f"hf://xyliu6/koniq10k-1024x768/{nm}"
        if not g.ya(url=url, fecha="<=2014"):
            g(T.reintentar(z.read, nm), "jpg", url=url, fecha="<=2014")
    g.cerrar()


FUENTES = {"sofake": f_sofake, "civitai": f_civitai, "koniq": f_koniq}


def cmd_pool(*nombres):
    for nm in nombres or FUENTES:
        try:
            FUENTES[nm]()
        except Exception as e:  # noqa: BLE001
            print("FALLO", nm, repr(e)[:200], flush=True)


if __name__ == "__main__":
    orden, args = sys.argv[1], sys.argv[2:]
    if orden == "pool":
        cmd_pool(*args)
    elif orden == "tipos":
        T.cmd_tipos()
    elif orden == "elegir":
        T.cmd_elegir()
    elif orden == "igualar":
        T.cmd_igualar()
    elif orden == "evaluar":
        T.cmd_evaluar(*args)
    elif orden == "global":
        T.cmd_global(args[0], float(args[1]))
