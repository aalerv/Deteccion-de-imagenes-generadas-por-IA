"""App Streamlit: sube una imagen y devuelve la probabilidad de que sea generada por IA.

    streamlit run app.py
"""
import sys
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia.detector import Detector  # noqa: E402

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

MODELO = RAIZ / "modelos" / "detector.pt"


@st.cache_resource
def cargar():
    return Detector.cargar(MODELO)


st.set_page_config(page_title="Detector de imagenes generadas por IA")
st.title("Detector de imagenes generadas por IA")
st.caption("Sondas lineales sobre capas intermedias de CLIP ViT-L/14, entrenadas con Tiny-GenImage. "
           "Prototipo de investigacion: no sirve como prueba de nada.")

if not MODELO.exists():
    st.error("Falta el modelo. Ejecuta antes `python scripts/entrenar_app.py`.")
    st.stop()

archivo = st.file_uploader("Imagen", type=["jpg", "jpeg", "png", "webp", "bmp", "gif", "tif", "tiff",
                                           "heic", "heif", "avif"])
if archivo:
    im = ImageOps.exif_transpose(Image.open(archivo)).convert("RGB")
    st.image(im, use_container_width=True)
    detector = cargar()
    p = float(detector.probabilidades([im])[0])
    st.metric("Probabilidad de imagen generada", f"{p:.1%}")
    st.progress(p)
    st.write("Veredicto: **generada por IA**" if p >= detector.umbral else "Veredicto: **real**")
    st.caption(f"Umbral de decision: {detector.umbral:.2f} (elegido en validacion)")
    st.caption("El modelo solo ha visto 7 generadores de 2022-2023. Con generadores "
               "nuevos, recortes o capturas de pantalla la probabilidad es poco fiable.")
