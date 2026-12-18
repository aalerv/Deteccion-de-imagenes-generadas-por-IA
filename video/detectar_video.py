"""Dice si uno o varios videos parecen reales o generados por IA.

    python video/detectar_video.py clip.mp4 otro.mov
    python video/detectar_video.py clip.mp4 --modo imagen --fotogramas 16 --igualado

Necesita ffmpeg y ffprobe en el PATH (o FFMPEG_DIR con su carpeta bin).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import video_ia  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+")
    ap.add_argument("--fotogramas", type=int, default=video_ia.N_FOTOGRAMAS)
    ap.add_argument("--igualado", action="store_true",
                    help="recorte cuadrado a 512 px y H.264 antes de puntuar, como en la evaluacion")
    ap.add_argument("--modelo", default=str(video_ia.RAIZ / "modelos" / "detector.pt"))
    ap.add_argument("--modo", choices=["sonda", "imagen"], default=None,
                    help="sonda: entrenada con video (por defecto si existe); imagen: el detector de imagenes tal cual")
    a = ap.parse_args()
    det = video_ia.DetectorVideo(a.modelo, a.modo)
    for v in a.videos:
        r = det.detectar(v, a.fotogramas, a.igualado)
        print(json.dumps({"video": v, **r}, ensure_ascii=False))


if __name__ == "__main__":
    main()
