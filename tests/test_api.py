"""Pruebas de la API. Por defecto usan un detector simulado, asi que no necesitan
GPU ni modelo; si existe modelos/detector.pt tambien se prueba con el real.

    pytest tests/test_api.py -q
"""
import io
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import api  # noqa: E402
from detector_ia.detector import Detector  # noqa: E402


class _Simulado:
    nombre = "simulado"
    disp = "cpu"
    umbral = 0.5
    calibracion = None
    franja = None
    calibrar = Detector.calibrar
    veredicto = Detector.veredicto

    def probabilidades(self, imagenes):
        # devuelve el brillo medio: permite comprobar que la imagen llega en RGB
        return np.array([np.asarray(im, dtype=np.float32).mean() / 255 for im in imagenes])


def _imagen(formato: str, modo: str = "RGB") -> bytes:
    im = Image.new(modo, (64, 48), (200, 30, 30) if modo == "RGB" else None)
    if modo == "RGBA":
        im = Image.new("RGBA", (64, 48), (0, 0, 0, 0))  # transparente: debe quedar blanca
    buf = io.BytesIO()
    if formato == "HEIF":
        pytest.importorskip("pillow_heif")
    im.save(buf, format=formato)
    return buf.getvalue()


@pytest.fixture()
def cliente(monkeypatch):
    monkeypatch.setattr(api.Detector, "cargar", classmethod(lambda cls, ruta: _Simulado()))
    with TestClient(api.app) as c:
        yield c


def test_salud(cliente):
    r = cliente.get("/salud")
    assert r.status_code == 200
    assert r.json()["estado"] == "ok"


@pytest.mark.parametrize("formato", ["JPEG", "PNG", "WEBP", "BMP", "GIF", "TIFF", "AVIF", "HEIF"])
def test_formatos(cliente, formato):
    r = cliente.post("/detectar", files={"archivo": (f"x.{formato.lower()}", _imagen(formato))})
    assert r.status_code == 200, r.text
    j = r.json()
    assert {"veredicto", "probabilidad_ia", "modelo", "umbral", "formato", "dimensiones"} <= set(j)
    assert j["dimensiones"] == [64, 48]
    assert j["veredicto"] in ("ia", "real", "dudosa")
    assert 0 <= j["probabilidad_ia"] <= 1


def test_transparencia_sobre_blanco(cliente):
    r = cliente.post("/detectar", files={"archivo": ("t.png", _imagen("PNG", "RGBA"))})
    assert r.json()["probabilidad_ia"] == pytest.approx(1.0)


def test_formato_no_valido(cliente):
    r = cliente.post("/detectar", files={"archivo": ("x.txt", b"esto no es una imagen")})
    assert r.status_code == 415
    assert "Formatos admitidos" in r.json()["detail"]


def test_archivo_demasiado_grande(cliente, monkeypatch):
    monkeypatch.setattr(api, "MAX_BYTES", 10)
    r = cliente.post("/detectar", files={"archivo": ("x.png", _imagen("PNG"))})
    assert r.status_code == 413


def test_lote(cliente):
    archivos = [("archivos", ("a.jpg", _imagen("JPEG"))), ("archivos", ("b.txt", b"nada")),
                ("archivos", ("c.webp", _imagen("WEBP")))]
    r = cliente.post("/detectar/lote", files=archivos)
    assert r.status_code == 200
    res = r.json()["resultados"]
    assert [x["archivo"] for x in res] == ["a.jpg", "b.txt", "c.webp"]
    assert res[1]["codigo"] == 415 and "veredicto" in res[0] and "veredicto" in res[2]


@pytest.mark.skipif(not (RAIZ / "modelos" / "detector.pt").exists(), reason="falta modelos/detector.pt")
def test_modelo_real():
    with TestClient(api.app) as c:
        r = c.post("/detectar", files={"archivo": ("x.jpg", _imagen("JPEG"))})
        assert r.status_code == 200
        assert 0 <= r.json()["probabilidad_ia"] <= 1


def test_interfaz_web(cliente):
    r = cliente.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    for recurso in ("/static/styles.css", "/static/app.js"):
        assert cliente.get(recurso).status_code == 200
