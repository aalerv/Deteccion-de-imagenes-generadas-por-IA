"""Crea un indice pequeno de imagenes sinteticas para probar el codigo sin descargar nada.

Las reales se guardan en JPEG y las "falsas" en PNG con un patron periodico
distinto por generador, asi que los detectores deberian separarlas.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

GEN = ["Real", "ADM", "BigGAN", "GLIDE", "Midjourney", "SD15", "VQDM", "Wukong"]

if __name__ == "__main__":
    destino = Path(sys.argv[1])
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    rng = np.random.default_rng(0)
    filas = []
    for part in ["train", "test"]:
        for k, g in enumerate(GEN):
            for i in range(n * (3 if g == "Real" else 1)):
                lado = 128 if g == "BigGAN" else 256
                base = rng.normal(128, 40, (lado, lado, 3))
                if g != "Real":
                    periodo = 2 + k % 4
                    base[::periodo, ::periodo] += 25
                im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
                ext = "jpg" if g == "Real" else "png"
                rel = Path("imagenes") / part / g / f"{len(filas):05d}.{ext}"
                (destino / rel).parent.mkdir(parents=True, exist_ok=True)
                im.save(destino / rel)
                filas.append({"ruta": rel.as_posix(), "particion": part, "generador": g,
                              "etiqueta": int(g != "Real"), "formato": ext})
    pd.DataFrame(filas).to_csv(destino / "indice.csv", index=False)
    print(len(filas), "imagenes en", destino)
