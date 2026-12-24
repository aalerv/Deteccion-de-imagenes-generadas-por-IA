"""Comprueba que las reales del test nuevo no repiten imagenes de entrenamiento o validacion (hash perceptual dHash
de 64 bits, distancia de Hamming <= 6): Flickr30k frente a COCO, Open Images, Unsplash, Tiny-GenImage reales y WIT;
WikiArt frente a WIT y PD12M. Escribe data/test_nuevo/duplicados.csv; las que coinciden se excluyen del test."""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))


def dhash(ruta):
    try:
        im = Image.open(ruta).convert("L").resize((9, 8), Image.BILINEAR)
        a = np.asarray(im, dtype=np.int16)
        bits = (a[:, 1:] > a[:, :-1]).flatten()
        return int(np.packbits(bits).view(">u8")[0]) - 2**63  # en int64
    except Exception:
        return 0


def hashes(rutas):
    with ProcessPoolExecutor(8) as ex:
        return np.array(list(ex.map(dhash, rutas, chunksize=64)), dtype=np.int64).view(np.uint64)


def hamming_min(a, b):
    out = np.empty(len(a), dtype=np.int64)
    for i in range(0, len(a), 256):
        x = np.bitwise_xor(a[i:i + 256, None], b[None, :])
        cnt = np.unpackbits(x.view(np.uint8).reshape(*x.shape, 8), axis=-1).sum(-1)
        out[i:i + 256] = cnt.min(1)
    return out


if __name__ == "__main__":
    from detector_ia import ampliado as A, busqueda as B
    from detector_ia.datos import REAL, cargar_config, cargar_indice
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    t = pd.read_csv(RAIZ / "data" / "test_nuevo" / "indice.csv")
    t = t[t.etiqueta == 0]
    rutas_t = [str(RAIZ / "data" / "test_nuevo" / r) for r in t.ruta]
    ref = {"mod": list(ba.bm.mod.ruta), "oi": list(ba.df["oi"].ruta), "var": list(ba.df["var"].ruta),
           "rv": list(ba.df["rv"].ruta), "tiny_real": list(b.train.ruta[b.train.generador == REAL])}
    ht = hashes(rutas_t)
    res = pd.DataFrame({"ruta": t.ruta.to_numpy(), "fuente": t.fuente.to_numpy()})
    for k, rs in ref.items():
        res[f"dist_{k}"] = hamming_min(ht, hashes(rs))
        print(k, len(rs), flush=True)
    d = res.filter(like="dist_").min(1)
    res["duplicada"] = d <= 6
    res.to_csv(RAIZ / "data" / "test_nuevo" / "duplicados.csv", index=False)
    print(res.groupby("fuente").duplicada.agg(["sum", "count"]))
