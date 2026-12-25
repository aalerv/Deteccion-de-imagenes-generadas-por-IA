"""Prueba grande (unas 2000 imagenes: 1000 reales y 1000 de IA) para juzgar el modelo actual y el de la sexta ronda.

Pasos:
  pool     baja candidatas de cada fuente, con los bytes originales, a pruebas_web_2000/pool/<fuente>/
  tipos    tipo de contenido (CLIP sin entrenar, por texto), marca de contenido no apto y dHash de cada candidata
  elegir   eleccion con semilla fija: mismos tipos en las dos clases, como mucho 200 por fuente y clase,
           sin duplicados de imagenes ya usadas (entrenamiento, validacion, tests, OpenFake, pruebas_web) ni
           repetidas en la muestra. Cierra la lista en pruebas_web_2000/origen.csv ANTES de ver predicciones
  igualar  copia donde todas pasan por el mismo tamano maximo y la misma recompresion, con el mismo reparto de
           formatos en las dos clases (pruebas_web_2000/igualadas/)
  evaluar  pasa las dos versiones por la API (http://127.0.0.1:8000/detectar) y guarda las predicciones
  global   solo cifras globales (sin desgloses ni imagenes), para no gastar el conjunto

    python scripts/test2000.py pool [fuente ...]
    python scripts/test2000.py tipos
    python scripts/test2000.py elegir
    python scripts/test2000.py igualar
    python scripts/test2000.py evaluar <nombre_modelo>
    python scripts/test2000.py global <nombre_modelo>
"""
import hashlib
import io
import json
import random
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
SAL = RAIZ / "pruebas_web_2000"
POOL = SAL / "pool"
SEMILLA = 2000
TOPE_FUENTE = 200        # como mucho el 20 % de cada clase de una misma fuente
N_CLASE = 1000

TIPOS = {
    "personas": ["a photo of a person", "a photo of people", "a portrait photo of a man or a woman"],
    "calle": ["a photo of a city street", "a photo of buildings in a town", "a street view photo"],
    "comida": ["a photo of food", "a photo of a meal on a plate", "a photo of a drink"],
    "producto": ["a photo of a product", "a photo of an object for sale", "a photo of an electronic device"],
    "animales": ["a photo of an animal", "a photo of a pet", "a photo of a wild animal"],
    "paisajes": ["a landscape photo", "a photo of nature, mountains or the sea", "a photo of the sky"],
    "estudio": ["a studio photo with a plain background", "a professional studio portrait", "a fashion photo shoot"],
    "ilustracion": ["an illustration", "an anime drawing", "a painting", "a cartoon"],
    "capturas": ["a screenshot of a website", "a screenshot of a phone app", "a screenshot of software",
                 "an infographic with text"],
}
NO_APTO = ["nudity", "a sexual image", "a violent image with blood", "a gory image", "underwear or lingerie"]


def rng_de(nombre):
    return random.Random(f"{SEMILLA}-{nombre}")


def fs_hf():
    from huggingface_hub import HfFileSystem
    return HfFileSystem()


def reintentar(f, *a, n=6, **k):
    for i in range(n):
        try:
            return f(*a, **k)
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            espera = 60 if "429" in msg else 5 * (i + 1)
            print("  reintento", i + 1, msg[:120], "espera", espera, flush=True)
            time.sleep(espera)
    raise RuntimeError("sin exito")


class Guardar:
    def __init__(self, fuente, clase, licencia):
        self.fuente, self.clase, self.licencia = fuente, clase, licencia
        self.dir = POOL / fuente
        self.dir.mkdir(parents=True, exist_ok=True)
        self.filas = []

    def ya(self, generador="", url="", fecha="", extra=""):
        """Si la siguiente imagen ya se bajo en una ejecucion anterior, la apunta y devuelve True."""
        hay = sorted(self.dir.glob(f"{self.fuente}_{len(self.filas):04d}.*"))
        if not hay:
            return False
        self.filas.append(dict(archivo=f"pool/{self.fuente}/{hay[0].name}", fuente=self.fuente, clase=self.clase,
                               generador=generador, url=url, licencia=self.licencia, fecha=fecha, extra=extra))
        return True

    def __call__(self, datos, ext, generador="", url="", fecha="", extra=""):
        i = len(self.filas)
        nombre = f"{self.fuente}_{i:04d}.{ext.lower().lstrip('.')}"
        (self.dir / nombre).write_bytes(datos)
        self.filas.append(dict(archivo=f"pool/{self.fuente}/{nombre}", fuente=self.fuente, clase=self.clase,
                               generador=generador, url=url, licencia=self.licencia, fecha=fecha, extra=extra))

    def cerrar(self):
        pd.DataFrame(self.filas).to_csv(SAL / f"pool_{self.fuente}.csv", index=False)
        print(self.fuente, len(self.filas), "candidatas", flush=True)


def leer_grupos(fs, ruta, grupos, columnas):
    import pyarrow.parquet as pq
    f = pq.ParquetFile(fs.open(ruta, block_size=2**20))
    for g in grupos:
        yield f.read_row_group(g, columns=columnas).to_pylist()


def num_grupos(fs, ruta):
    import pyarrow.parquet as pq
    return pq.ParquetFile(fs.open(ruta, block_size=2**18)).metadata.num_row_groups


def ext_de(b):
    try:
        return {"JPEG": "jpg", "PNG": "png", "WEBP": "webp", "GIF": "gif", "BMP": "bmp"}[Image.open(io.BytesIO(b)).format]
    except Exception:  # noqa: BLE001
        return None


def jxl_a_png(b):
    """JPEG XL (que el detector no lee) a PNG sin perdidas."""
    import pillow_jxl  # noqa: F401
    o = io.BytesIO()
    Image.open(io.BytesIO(b)).convert("RGB").save(o, "PNG")
    return o.getvalue()


# ---------------------------------------------------------------- reales
def f_flickr2k(n=150):
    g = Guardar("flickr2k", "real", "Flickr2K (fotos de Flickr, uso en investigacion)")
    fs = fs_hf()
    z = zipfile.ZipFile(fs.open("datasets/yangtao9009/Flickr2K/Flickr2K.zip", block_size=2**20))
    nombres = sorted(i.filename for i in z.infolist() if i.filename.endswith(".png"))
    for nm in rng_de("flickr2k").sample(nombres, 230)[:n]:
        if not g.ya(url=f"hf://yangtao9009/Flickr2K/{nm}", fecha="<=2017"):
            g(reintentar(z.read, nm), "png", url=f"hf://yangtao9009/Flickr2K/{nm}", fecha="<=2017")
    g.cerrar()


def f_parquet(fuente, repo, patron, n, licencia, col="image", grupos_por=3, fecha="", filtro=None, clase="real",
              generador=""):
    g = Guardar(fuente, clase, licencia)
    fs, r = fs_hf(), rng_de(fuente)
    from huggingface_hub import HfApi
    rutas = sorted(x for x in HfApi().list_repo_files(repo, repo_type="dataset") if patron in x and x.endswith(".parquet"))
    elegidas = r.sample(rutas, min(len(rutas), max(1, n // 100)))
    por = int(np.ceil(n / len(elegidas)))
    for ruta in elegidas:
        full = f"datasets/{repo}/{ruta}"
        ng = reintentar(num_grupos, fs, full)
        orden = r.sample(range(ng), ng)
        filas = []
        for gr in orden[:grupos_por]:  # grupos de filas hasta tener las que tocan de este archivo
            filas += reintentar(lambda: next(leer_grupos(fs, full, [gr], None)))
            if len([x for x in filas if not filtro or filtro(x)]) >= por:
                break
        if filtro:
            filas = [x for x in filas if filtro(x)]
        for x in r.sample(filas, min(por, len(filas))):
            im = x[col]
            b = im["bytes"] if isinstance(im, dict) else im
            e = ext_de(b)
            if e:
                g(b, e, generador=generador, url=f"hf://{repo}/{ruta}", fecha=fecha or str(x.get("date", "")))
    g.cerrar()


def f_danbooru(n=300):
    g = Guardar("danbooru", "real", "Danbooru (danbooru2024-sfw, deepghs), solo rating general")
    fs, r = fs_hf(), rng_de("danbooru")
    import pyarrow.parquet as pq
    f = pq.ParquetFile(fs.open("datasets/deepghs/danbooru2024-sfw/metadata.parquet", block_size=2**22))
    cols = ["id", "created_at", "rating", "file_ext", "file_size", "image_width", "image_height", "tag_string_meta"]
    t = f.read_row_group(0, columns=cols).to_pandas().reset_index()
    t = t[(t.rating == "g") & (t.created_at < "2021") & t.file_ext.isin(["jpg", "png"]) & (t.file_size < 4e6)
          & (t[["image_width", "image_height"]].min(axis=1) >= 512)]
    t = t[~t.tag_string_meta.fillna("").str.contains("ai-generated|ai-assisted")]
    t = t.copy()
    t["tar"] = t.id % 1000
    tars = r.sample(sorted(t.tar.unique()), 40)
    por = int(np.ceil(n / len(tars)))
    for tr in tars:
        idx = json.load(fs.open(f"datasets/deepghs/danbooru2024-sfw/images/{tr:04d}.json"))["files"]
        cand = t[t.tar == tr]
        cand = cand[[f"{i}.{e}" in idx for i, e in zip(cand.id, cand.file_ext)]]
        with fs.open(f"datasets/deepghs/danbooru2024-sfw/images/{tr:04d}.tar", block_size=2**16) as fh:
            for _, x in cand.sample(min(por, len(cand)), random_state=r.randint(0, 10**6)).iterrows():
                info = idx[f"{x.id}.{x.file_ext}"]
                fh.seek(info["offset"])
                g(fh.read(info["size"]), x.file_ext, url=f"https://danbooru.donmai.us/posts/{x.id}",
                  fecha=str(x.created_at)[:10])
    g.cerrar()


def f_screenspot(n=250):
    g = Guardar("screenspot", "real", "ScreenSpot-v2 (Apache-2.0)")
    fs = fs_hf()
    z = zipfile.ZipFile(fs.open("datasets/OS-Copilot/ScreenSpot-v2/screenspotv2_image.zip", block_size=2**20))
    infos = [i for i in z.infolist() if i.filename.endswith(".png") and i.file_size < 6e6]
    for i in rng_de("screenspot").sample(infos, min(n, len(infos))):
        g(reintentar(z.read, i.filename), "png", url=f"hf://OS-Copilot/ScreenSpot-v2/{i.filename}", fecha="2024")
    g.cerrar()


# ---------------------------------------------------------------- IA
def f_archivos(fuente, repo, n, licencia, generador, filtro, fecha="", clase="ia"):
    g = Guardar(fuente, clase, licencia)
    from huggingface_hub import HfApi, hf_hub_url
    import requests
    archivos = sorted(x for x in HfApi().list_repo_files(repo, repo_type="dataset") if filtro(x))
    for a in rng_de(fuente).sample(archivos, min(n, len(archivos))):
        url = hf_hub_url(repo, a, repo_type="dataset")
        gen = generador(a) if callable(generador) else generador
        if g.ya(generador=gen, url=f"hf://{repo}/{a}", fecha=fecha):
            continue

        def baja():
            rr = requests.get(url, timeout=120)
            if rr.status_code == 429:
                raise RuntimeError("429")
            rr.raise_for_status()
            return rr.content
        b = reintentar(baja)
        extra = ""
        if a.lower().endswith(".jxl"):
            b, extra = jxl_a_png(b), "jxl convertida a png"
        e = ext_de(b)
        if e:
            g(b, e, generador=gen, url=f"hf://{repo}/{a}", fecha=fecha, extra=extra)
    g.cerrar()


def f_goku(n=330):
    g = Guardar("nanobananapro", "ia", "CC BY 4.0 (Goku-OpenLab, imagenes publicadas en X)")
    fs, r = fs_hf(), rng_de("nanobananapro")
    import requests
    from huggingface_hub import hf_hub_url
    meta = [json.loads(lin) for lin in fs.open("datasets/Goku-OpenLab/nano-banana-pro-prompts-datasets/metadata.jsonl")]
    meta = [m for m in meta if (m.get("model_info") or {}).get("name") == "nano-banana-pro"
            and (m.get("spec") or {}).get("safety_rating") == "Safe for Work" and (m.get("media") or {}).get("images")]
    for m in r.sample(meta, min(n, len(meta))):
        a = m["media"]["images"][0]
        url = hf_hub_url("Goku-OpenLab/nano-banana-pro-prompts-datasets", a, repo_type="dataset")

        def baja():
            rr = requests.get(url, timeout=120)
            if rr.status_code == 429:
                raise RuntimeError("429")
            rr.raise_for_status()
            return rr.content
        try:
            b = reintentar(baja, n=3)
        except RuntimeError:
            continue
        e = ext_de(b)
        if e:
            g(b, e, generador="nano-banana-pro", url=m.get("sourceLink", ""), fecha=m.get("date", ""),
              extra=m.get("category", ""))
    g.cerrar()


RAPIDATA = {  # conjunto -> nombre del generador en la columna model1/model2
    "OpenAI-4o_t2i_human_preference": "4o", "HunyuanImage-2.1_t2i_human_preference": "hunyuan",
    "Reve-AI-Halfmoon_t2i_human_preference": "halfmoon", "xAI_Aurora_t2i_human_preferences": "aurora",
    "Ideogram-V2_t2i_human_preference": "ideogram", "Runway_Frames_t2i_human_preferences": "frames",
    "Imagen-4-ultra-24-7-25_t2i_human_preference": "imagen",
}


def f_rapidata(n=330, conjuntos=None, fuente="rapidata_pref"):
    conjuntos = conjuntos or RAPIDATA
    g = Guardar(fuente, "ia", "CDLA-Permissive-2.0 (Rapidata)")
    fs, r = fs_hf(), rng_de(fuente)
    from huggingface_hub import HfApi
    por = int(np.ceil(n / len(conjuntos)))
    for conj, clave in conjuntos.items():
        repo = f"Rapidata/{conj}"
        rutas = sorted(x for x in HfApi().list_repo_files(repo, repo_type="dataset") if x.endswith(".parquet"))
        hechas, vistos = 0, set()
        for ruta in r.sample(rutas, min(4, len(rutas))):
            full = f"datasets/{repo}/{ruta}"
            ng = reintentar(num_grupos, fs, full)
            filas = reintentar(lambda: next(leer_grupos(fs, full, [r.randrange(ng)],
                                                        ["prompt", "image1", "image2", "model1", "model2"])))
            r.shuffle(filas)
            for x in filas:
                if hechas >= por:
                    break
                for k in ("1", "2"):
                    modelo = str(x["model" + k])
                    if clave in modelo.lower() and x["prompt"] not in vistos:
                        im = x["image" + k]
                        b = im["bytes"] if isinstance(im, dict) else im
                        e = ext_de(b)
                        if e:
                            vistos.add(x["prompt"])
                            g(b, e, generador=modelo, url=f"hf://{repo}/{ruta}", fecha="2025")
                            hechas += 1
                        break
            if hechas >= por:
                break
        print("  rapidata", conj, hechas, flush=True)
    g.cerrar()


FUENTES = {
    # reales
    "flickr2k": f_flickr2k,
    "fashionpedia": lambda: f_parquet("fashionpedia", "sandrocaseiro/fashionpedia", "data/train", 300,
                                      "Fashionpedia (fotos de Flickr con licencia libre)", fecha="<=2019"),
    "docci": lambda: f_parquet("docci", "nicolollo/docci", "data/train", 300, "DOCCI (Google), CC BY 4.0",
                               col="image_file", grupos_por=1, fecha="2022-2023"),
    "abo": lambda: f_parquet("abo", "huggingface/amazon-berkeley-objects", "images_original/", 300,
                             "Amazon Berkeley Objects, CC BY 4.0", grupos_por=1, fecha="<=2019"),
    "streetview": lambda: f_parquet("streetview", "josefbednar/world-streetview-500k", "data/train", 200,
                                    "world-streetview-500k, CC BY-NC 4.0", grupos_por=2),
    "danbooru": f_danbooru,
    "screenspot": f_screenspot,
    # IA
    "rapidata_pref": f_rapidata,
    "nanobananapro": f_goku,
    "flux2klein": lambda: f_archivos("flux2klein", "agentlans/FLUX.2-klein-4B-stock-photos", 330, "CC0",
                                     "flux.2-klein-4b", lambda a: a.startswith("data/") and a.endswith(".jpg"), "2026"),
    "joycn": lambda: f_archivos("joycn", "JoyCN/ai-generated-ecommerce-images", 330, "CC0",
                                "gemini-3.1-flash-image o gpt-image-2",
                                lambda a: a.endswith(".png") and not a.startswith("skin_allergy"), "2026"),
    "zimage": lambda: f_archivos("zimage", "lrzjason/ZImageTurboGen", 330, "Apache-2.0", "z-image-turbo",
                                 lambda a: a.endswith(".webp"), "2025"),
    "gptanime": lambda: f_archivos("gptanime", "ifmain/gptimage-1-anime-girls", 214, "sin licencia declarada",
                                   "gpt-image-1", lambda a: a.endswith(".png"), "2025"),
}


def cmd_pool(nombres):
    SAL.mkdir(exist_ok=True)
    nombres = nombres or [k for k in FUENTES if not (SAL / f"pool_{k}.csv").exists()]

    def uno(k):
        try:
            FUENTES[k]()
        except Exception as e:  # noqa: BLE001
            print("FALLO", k, repr(e)[:300], flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(uno, nombres))



def pool_completo():
    d = pd.concat([pd.read_csv(f) for f in sorted(SAL.glob("pool_*.csv")) if f.name != "pool_tipos.csv"], ignore_index=True)
    return d


def cmd_tipos():
    import open_clip
    import torch
    from duplicados_test_nuevo import hashes
    d = pool_completo()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    modelo, _, prep = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai", device=dev)
    tok = open_clip.get_tokenizer("ViT-L-14")
    modelo.eval()
    textos, clave = [], []
    for t, fr in TIPOS.items():
        textos += fr; clave += [t] * len(fr)
    textos += NO_APTO + ["a normal safe photo", "a normal safe illustration"]
    clave += ["no_apto"] * len(NO_APTO) + ["apto", "apto"]
    with torch.no_grad():
        te = modelo.encode_text(tok(textos).to(dev)).float()
        te = te / te.norm(dim=-1, keepdim=True)
    tipos, noapto, ancho, alto, formato = [], [], [], [], []
    clave = np.array(clave)
    nombres_t = list(TIPOS)
    for i in range(0, len(d), 32):
        ims = []
        for a in d.archivo[i:i + 32]:
            try:
                im = Image.open(SAL / a)
                formato.append(im.format); ancho.append(im.size[0]); alto.append(im.size[1])
                ims.append(prep(im.convert("RGB")))
            except Exception:  # noqa: BLE001
                formato.append(None); ancho.append(0); alto.append(0)
                ims.append(torch.zeros(3, 224, 224))
        with torch.no_grad():
            ie = modelo.encode_image(torch.stack(ims).to(dev)).float()
            ie = ie / ie.norm(dim=-1, keepdim=True)
            sim = (100 * ie @ te.T).cpu().numpy()
        for fila in sim:
            pt = [fila[clave == t].max() for t in nombres_t]
            tipos.append(nombres_t[int(np.argmax(pt))])
            # probabilidad de contenido no apto frente a todas las descripciones (tipos incluidos)
            e = np.exp(fila - fila.max())
            noapto.append(float(e[clave == "no_apto"].sum() / e.sum()))
        print(i, flush=True) if i % 1024 == 0 else None
    d["tipo"], d["no_apto"], d["ancho"], d["alto"], d["formato"] = tipos, noapto, ancho, alto, formato
    d["bytes"] = [(SAL / a).stat().st_size for a in d.archivo]
    d["dhash"] = hashes([str(SAL / a) for a in d.archivo]).view(np.int64)
    d.to_csv(SAL / "pool_tipos.csv", index=False)
    print(pd.crosstab(d.tipo, d.clase))
    print(pd.crosstab(d.fuente, d.tipo))


def ref_hashes():
    from duplicados_test_nuevo import hashes
    ref = np.load(RAIZ / "pruebas_web" / "ref_hashes.npy")
    pw = sorted(str(p) for p in (RAIZ / "pruebas_web").rglob("*") if p.suffix.lower() in
                (".jpg", ".jpeg", ".png", ".webp"))
    return np.concatenate([ref, hashes(pw)])


def cmd_elegir():
    from duplicados_test_nuevo import hamming_min
    d = pd.read_csv(SAL / "pool_tipos.csv")
    d["estado"] = "ok"
    d.loc[d.formato.isna(), "estado"] = "no se abre"
    d.loc[(d.estado == "ok") & (d[["ancho", "alto"]].min(axis=1) < 256), "estado"] = "lado menor de 256 px"
    d.loc[(d.estado == "ok") & (d.no_apto > 0.5), "estado"] = "posible contenido no apto"
    h = d.dhash.to_numpy(np.int64).view(np.uint64)
    dist = hamming_min(h, ref_hashes())  # noqa
    d["dist_ref"] = dist
    d.loc[(d.estado == "ok") & (dist <= 6), "estado"] = "duplicada de una ya usada"
    # orden al azar fijo; dentro de la muestra, se queda la primera de cada grupo de casi iguales
    d = d.sample(frac=1, random_state=SEMILLA).reset_index(drop=True)
    vistos = np.zeros(0, dtype=np.uint64)
    for i in d.index[d.estado == "ok"]:
        hi = np.array([d.dhash[i]], dtype=np.int64).view(np.uint64)
        if len(vistos) and hamming_min(hi, vistos)[0] <= 6:
            d.loc[i, "estado"] = "repetida en la muestra"
        else:
            vistos = np.append(vistos, hi)
    ok = d[d.estado == "ok"]
    disp = pd.crosstab(ok.tipo, ok.clase)
    print("disponibles por tipo\n", disp)
    m = disp.min(axis=1)
    objetivo = m.copy()
    if m.sum() > N_CLASE:
        obj = m * N_CLASE / m.sum()
        objetivo = np.floor(obj).astype(int)
        resto = N_CLASE - objetivo.sum()
        for t in (obj - objetivo).sort_values(ascending=False).index[:resto]:
            objetivo[t] += 1
    elegido = {}
    for clase in ("ia", "real"):
        cuenta_f = {}
        sel = []
        for t in objetivo.sort_values().index:  # primero los tipos escasos
            c = ok[(ok.clase == clase) & (ok.tipo == t)]
            colas = {f: list(g.index) for f, g in c.groupby("fuente")}
            n = 0
            while n < objetivo[t] and any(colas.values()):
                for f in sorted(colas, key=lambda f: cuenta_f.get(f, 0)):
                    if n >= objetivo[t]:
                        break
                    if colas[f] and cuenta_f.get(f, 0) < TOPE_FUENTE:
                        sel.append(colas[f].pop(0)); cuenta_f[f] = cuenta_f.get(f, 0) + 1; n += 1
                    elif cuenta_f.get(f, 0) >= TOPE_FUENTE:
                        colas[f] = []
        elegido[clase] = sel
    # mismos tipos en las dos clases: si una clase no llego al objetivo de un tipo, se recorta la otra
    for t in objetivo.index:
        a = [i for i in elegido["ia"] if d.tipo[i] == t]
        b = [i for i in elegido["real"] if d.tipo[i] == t]
        k = min(len(a), len(b))
        for cl, lst in (("ia", a), ("real", b)):
            for i in lst[k:]:
                elegido[cl].remove(i)
    d["elegida"] = False
    d.loc[elegido["ia"] + elegido["real"], "elegida"] = True
    d.loc[(d.estado == "ok") & ~d.elegida, "estado"] = "sobrante (cuota de tipo o de fuente)"
    d.to_csv(SAL / "origen.csv", index=False)
    e = d[d.elegida]
    print(pd.crosstab(e.tipo, e.clase, margins=True))
    print(pd.crosstab(e.fuente, e.clase, margins=True))
    print(d.groupby(["clase", "estado"]).size())


FORMATOS = [("JPEG", 0.60), ("WEBP", 0.25), ("PNG", 0.15)]
LADO_MAX = 1024


def cmd_igualar():
    d = pd.read_csv(SAL / "origen.csv")
    d = d[d.elegida].sort_values("archivo").reset_index(drop=True)
    r = np.random.default_rng(SEMILLA)
    sal = SAL / "igualadas"
    sal.mkdir(exist_ok=True)
    filas = []
    for clase, g in d.groupby("clase"):
        n = len(g)
        cuentas = [int(round(p * n)) for _, p in FORMATOS]
        cuentas[0] += n - sum(cuentas)
        fmts = sum([[f] * c for (f, _), c in zip(FORMATOS, cuentas)], [])
        r.shuffle(fmts)
        calidades = r.integers(70, 96, n)
        for (_, x), f, q in zip(g.iterrows(), fmts, calidades):
            im = Image.open(SAL / x.archivo).convert("RGB")
            s = LADO_MAX / max(im.size)
            if s < 1:
                im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
            ext = {"JPEG": "jpg", "WEBP": "webp", "PNG": "png"}[f]
            nombre = Path(x.archivo).stem + "." + ext
            kw = {"quality": int(q)} if f in ("JPEG", "WEBP") else {}
            im.save(sal / nombre, f, **kw)
            filas.append(dict(archivo=x.archivo, igualada=f"igualadas/{nombre}", formato_igualada=f,
                              calidad=int(q) if kw else None))
    pd.DataFrame(filas).to_csv(SAL / "igualadas.csv", index=False)
    t = pd.DataFrame(filas).merge(d[["archivo", "clase"]])
    print(pd.crosstab(t.formato_igualada, t.clase))


def cmd_evaluar(modelo, url="http://127.0.0.1:8000/detectar"):
    import requests
    d = pd.read_csv(SAL / "origen.csv")
    d = d[d.elegida].merge(pd.read_csv(SAL / "igualadas.csv"), on="archivo")
    for cond, col in (("original", "archivo"), ("igualada", "igualada")):
        res = []
        for _, x in d.iterrows():
            ruta = SAL / x[col]
            j = requests.post(url, files={"archivo": (ruta.name, ruta.read_bytes())}, timeout=120).json()
            res.append({"archivo": x.archivo, "clase": x.clase, "veredicto": j.get("veredicto"),
                        "puntuacion": j.get("puntuacion"), "probabilidad_ia": j.get("probabilidad_ia")})
        pd.DataFrame(res).to_csv(SAL / f"pred_{modelo}_{cond}.csv", index=False)
        print(modelo, cond, "hecho", flush=True)


def metricas(p, umbral):
    """Decision binaria: IA si la puntuacion llega al umbral (las dudosas tambien cuentan a un lado u otro)."""
    y = (p.clase == "ia").to_numpy()
    pos = (p.puntuacion >= umbral).to_numpy()
    tp = (pos & y).sum(); fp = (pos & ~y).sum(); fn = (~pos & y).sum()
    return dict(f1=2 * tp / max(1, 2 * tp + fp + fn), exactitud=((pos == y).mean()),
                reales_bien=(~pos[~y]).mean(), ia_bien=pos[y].mean())


def cmd_global(modelo, umbral):
    r = np.random.default_rng(0)
    for cond in ("igualada", "original"):
        p = pd.read_csv(SAL / f"pred_{modelo}_{cond}.csv")
        m = metricas(p, umbral)
        ic = {k: [] for k in m}
        ia, re = p[p.clase == "ia"], p[p.clase == "real"]
        for _ in range(2000):
            b = pd.concat([ia.sample(len(ia), replace=True, random_state=r.integers(1e9)),
                           re.sample(len(re), replace=True, random_state=r.integers(1e9))])
            for k, v in metricas(b, umbral).items():
                ic[k].append(v)
        print(f"== {modelo} {cond}: {len(re)} reales, {len(ia)} IA, umbral {umbral}")
        for k, v in m.items():
            lo, hi = np.percentile(ic[k], [2.5, 97.5])
            print(f"   {k}: {v:.3f} (IC 95 % {lo:.3f}-{hi:.3f})")
        print("   veredictos (fraccion por clase):")
        print(pd.crosstab(p.clase, p.veredicto, normalize="index").round(3).to_string())


if __name__ == "__main__":
    ac = sys.argv[1]
    if ac == "pool":
        cmd_pool(sys.argv[2:])
    elif ac == "tipos":
        cmd_tipos()
    elif ac == "elegir":
        cmd_elegir()
    elif ac == "igualar":
        cmd_igualar()
    elif ac == "evaluar":
        cmd_evaluar(sys.argv[2], *(sys.argv[3:4]))
    elif ac == "global":
        cmd_global(sys.argv[2], float(sys.argv[3]))
