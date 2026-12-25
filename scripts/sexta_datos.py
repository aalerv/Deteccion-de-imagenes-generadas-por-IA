"""Datos de la sexta ronda: IA de 2025-2026 y reales de los mismos tipos (paisajes, producto y estudio,
ilustracion), de fuentes distintas de las de la prueba de 2000 (pruebas_web_2000) y de pruebas_web.

Particion por fuente: una fuente de IA (Qwen-Image 2512) y una de reales (Lamoda) quedan enteras para
validacion ("no vista"); en las demas, un 25 % de las imagenes (por nombre de archivo) va a validacion
("vista") y el resto a entrenamiento. Se quitan las casi iguales (dHash, distancia <= 6) a cualquier imagen
ya usada, a las de pruebas_web y a las de la prueba de 2000.

    python scripts/sexta_datos.py bajar [fuente ...]
    python scripts/sexta_datos.py indice
"""
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import test2000 as T  # noqa: E402

DIR = RAIZ / "data" / "sexta"
T.SAL, T.POOL = DIR, DIR / "pool"
VAL_NO_VISTA = {"qwen2512", "lamoda"}


def ext(*sufijos):
    return lambda a: a.lower().endswith(sufijos)


FUENTES = {
    # IA
    "flux2": lambda: T.f_archivos("flux2", "FredyRivera-dev/Flux2-Image", 400, "Apache-2.0", "flux.2",
                                  lambda a: a.startswith("images_") and a.endswith(".png"), "2026"),
    "qwen2512": lambda: T.f_archivos("qwen2512", "stablellama/Qwen-Image-2512_samples", 250, "CC BY-SA 4.0",
                                     "qwen-image-2512", ext(".jxl"), "2026"),
    "klein9b": lambda: T.f_archivos("klein9b", "stablellama/FLUX.2-klein-base-9B_samples", 250, "CC BY 4.0",
                                    "flux.2-klein-9b", lambda a: a.startswith("data/") and a.endswith(".jxl"), "2026"),
    "persona": lambda: T.f_archivos("persona", "retowyss/Persona-Fluxed-10k-2608", 150, "CC BY 4.0",
                                    "flux (persona-fluxed)", ext(".png"), "2026"),
    "gptimage1": lambda: T.f_archivos("gptimage1", "Tungtom2004/Output_dataset_gptImage1", 250,
                                      "sin licencia declarada", "gpt-image-1", ext(".png"), "2025"),
    "mj61": lambda: T.f_archivos("mj61", "saq1b/midjourney-v6.1", 250, "MIT", "midjourney-6.1", ext(".png"), "2024"),
    "gpt4o": lambda: T.f_parquet("gpt4o", "yufan/GPT4O_Image_T2I", "data/train", 500, "sin licencia declarada",
                                 grupos_por=2, fecha="2025", clase="ia", generador="gpt-4o"),
    "nbpro": lambda: T.f_parquet("nbpro", "kaupane/nano-banana-pro-gen", "data/train", 200, "sin licencia declarada",
                                 grupos_por=2, fecha="2026", clase="ia", generador="nano-banana-pro"),
    "bwillus": lambda: T.f_parquet("bwillus", "anokimchen/BW_illustrations_t2i_512x512", "data/train", 300,
                                   "Apache-2.0", grupos_por=1, fecha="2026", clase="ia", generador="flux.2-klein"),
    "rapidata6": lambda: T.f_rapidata(200, {"OpenGVLab_Lumina_t2i_human_preference": "lumina",
                                            "Recraft-V2_t2i_human_preference": "recraft"}, fuente="rapidata6"),
    # reales
    "div2k": lambda: T.f_archivos("div2k", "dwchoi/div2k800-ffhq1000", 200, "DIV2K (investigacion)", "",
                                  lambda a: a.startswith("DIV2K_train_HR/"), "2017", clase="real"),
    "ffhq": lambda: T.f_archivos("ffhq", "dwchoi/div2k800-ffhq1000", 200, "FFHQ (Flickr, CC)", "",
                                 lambda a: a.startswith("FFHQ_1000/"), "<=2019", clase="real"),
    "lamoda": lambda: T.f_parquet("lamoda", "PestoRosso/lamoda-fashion-product-images", "data/train", 500, "MIT",
                                  grupos_por=2, fecha="", clase="real"),
    "amazon": lambda: T.f_archivos("amazon", "Waseem2106/ecommerce-products-60k", 600, "sin licencia declarada",
                                   "", ext(".jpg"), "", clase="real"),
    "imagenetr": lambda: T.f_parquet("imagenetr", "axiong/imagenet-r", "test/", 800, "MIT (ImageNet-R)",
                                     grupos_por=2, fecha="2020", clase="real"),
}


def cmd_bajar(nombres):
    DIR.mkdir(parents=True, exist_ok=True)
    nombres = nombres or [k for k in FUENTES if not (DIR / f"pool_{k}.csv").exists()]

    def uno(k):
        try:
            FUENTES[k]()
        except Exception as e:  # noqa: BLE001
            print("FALLO", k, repr(e)[:300], flush=True)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(uno, nombres))


def cmd_indice():
    from duplicados_test_nuevo import hamming_min
    if not (DIR / "pool_tipos.csv").exists():
        T.cmd_tipos()  # tipo de contenido, contenido no apto, tamano y dHash (escribe data/sexta/pool_tipos.csv)
    d = pd.read_csv(DIR / "pool_tipos.csv")
    d["ruta"] = [str(DIR / a) for a in d.archivo]
    d["lado_min"] = d[["ancho", "alto"]].min(axis=1)
    ref = T.ref_hashes()
    t2000 = pd.read_csv(RAIZ / "pruebas_web_2000" / "pool_tipos.csv").dhash.to_numpy(np.int64).view(np.uint64)
    d["dist"] = hamming_min(d.dhash.to_numpy(np.int64).view(np.uint64), np.concatenate([ref, t2000]))
    d["estado"] = np.where(d.lado_min < 256, "lado menor de 256 px", np.where(d.no_apto > 0.5, "posible no apto",
                           np.where(d.dist <= 6, "duplicada", "ok")))
    # repetidas dentro de los datos nuevos
    h = d.dhash.to_numpy(np.int64).view(np.uint64)
    vistos = np.zeros(0, dtype=np.uint64)
    for i in np.flatnonzero(d.estado == "ok"):
        if len(vistos) and hamming_min(h[i:i + 1], vistos)[0] <= 6:
            d.loc[i, "estado"] = "repetida"
        else:
            vistos = np.append(vistos, h[i:i + 1])
    cuarto = [int(hashlib.md5(a.encode()).hexdigest(), 16) % 4 == 0 for a in d.archivo]
    d["parte"] = np.where(d.fuente.isin(VAL_NO_VISTA), "val_no_vista", np.where(cuarto, "val", "train"))
    d["etiqueta"] = (d.clase == "ia").astype(int)
    d.to_csv(DIR / "indice_todo.csv", index=False)
    ok = d[d.estado == "ok"].reset_index(drop=True)
    ok.to_csv(DIR / "indice.csv", index=False)
    print(d.groupby(["clase", "fuente", "estado"]).size().to_string())
    print(pd.crosstab([ok.clase, ok.fuente], ok.parte))


if __name__ == "__main__":
    {"bajar": lambda: cmd_bajar(sys.argv[2:]), "indice": cmd_indice}[sys.argv[1]]()
