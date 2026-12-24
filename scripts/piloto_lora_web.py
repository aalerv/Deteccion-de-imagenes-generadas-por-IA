"""Piloto de afinado LoRA de las capas intermedias de CLIP con la cadena web (ronda F1).

Entrena con la particion de entrenamiento de todos los grupos (sin las reales de validacion de
Unsplash/COCO/Open Images ni las falsas recientes de validacion) y, en cada imagen, una condicion al
azar de las que usan las sondas (archivo tal cual, doble JPEG, mitad o cadena web), con volteo.
Mide en validacion: reales reservadas (PD12M y webs) y reales actuales de validacion frente a las
falsas recientes de validacion, en original y en web. Guarda las probabilidades para combinarlas
con las sondas en scripts/f1_validacion.py.

    python scripts/piloto_lora_web.py --n 24000 --epocas 1
"""
import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

from detector_ia import ampliado as A, busqueda as B, extractores as E, lora  # noqa: E402
from detector_ia.datos import REAL, abrir, cargar_config, cargar_indice, perturbar  # noqa: E402


class Conjunto(torch.utils.data.Dataset):
    def __init__(self, filas, transform, entrenamiento):
        self.filas, self.t, self.ent = filas, transform, entrenamiento  # (ruta, y, condiciones)

    def __len__(self):
        return len(self.filas)

    def __getitem__(self, i):
        ruta, y, conds = self.filas[i]
        c = random.choice(conds.split("|")) if self.ent else conds
        pe, jp = B._condiciones(c)[0]
        im = perturbar(E.aplicar_jpeg(abrir(ruta), ruta, jp), pe)
        if self.ent and random.random() < 0.5:
            im = im.transpose(0)
        return self.t(im), np.float32(y)


def grupos_validacion(ba):
    """Grupos de validacion: nombre -> (rutas, etiqueta)."""
    mod, oi, nf = ba.bm.mod, ba.df["oi"], ba.df["nf"]
    return {"rv": (ba.df["rv"].ruta.to_numpy(), 0),
            "act": (np.r_[mod.ruta.to_numpy()[ba.bm.mod_val], oi.ruta.to_numpy()[ba.oi_val]], 0),
            "nf_vistas": (nf.ruta.to_numpy()[ba.nf_val_vistas], 1),
            "nf_nuevas": (nf.ruta.to_numpy()[ba.nf_val_nuevas], 1)}


COND_VAL = {"orig": {0: "0", 1: "fi+90"}, "web": {0: "web1@0", 1: "web1@0"}}


def filas_entrenamiento(b, ba, n, frac=(0.30, 0.30, 0.25), semilla=0):
    rng = np.random.default_rng(semilla)
    tr = b.train
    gen = tr.generador.to_numpy()
    fal_t = tr.ruta.to_numpy()[gen != REAL]
    rea_t = tr.ruta.to_numpy()[rng.permutation(np.flatnonzero(gen == REAL))]
    nf = ba.df["nf"].ruta.to_numpy()[ba.nf_ent]
    falsas = [(r, 1, A.CONDS["tiny"]) for r in fal_t] + [(r, 1, A.CONDS["nf"]) for r in nf]
    F = len(falsas)
    mod = ba.bm.mod.ruta.to_numpy()[ba.bm.mod_ent]
    oi = ba.df["oi"].ruta.to_numpy()[ba.oi_ent]
    var = ba.df["var"].ruta.to_numpy()[ba.var_ent]
    k_in, k_mod, k_oi, k_var = A.reparto_reales(F, *frac[:2], len(rea_t), len(mod), len(oi), frac[2], len(var))
    reales = ([(r, 0, A.CONDS["tiny"]) for r in rea_t[:k_in]] + [(r, 0, A.CONDS["mod"]) for r in mod[:k_mod]]
              + [(r, 0, A.CONDS["oi"]) for r in oi[:k_oi]] + [(r, 0, A.CONDS["var"]) for r in var[:k_var]])
    sel_f = rng.permutation(len(falsas))[:n]
    sel_r = rng.permutation(len(reales))[:n]
    filas = [falsas[i] for i in sel_f] + [reales[i] for i in sel_r]
    random.Random(semilla).shuffle(filas)
    return filas


def entrenar(filas, epocas, lote, lr, lr_cab, rango, desde, capa, trabajadores=8, semilla=0):
    torch.manual_seed(semilla)
    random.seed(semilla)
    m = lora.ClipLoRA(capa=capa, desde=desde, rango=rango).to(lora.DISP)
    carga = torch.utils.data.DataLoader(Conjunto(filas, m.prep, True), batch_size=lote, shuffle=True, drop_last=True,
                                        num_workers=trabajadores, persistent_workers=True,
                                        generator=torch.Generator().manual_seed(semilla))
    pl = [p for nm, p in m.named_parameters() if p.requires_grad and not nm.startswith(("cabeza", "norma"))]
    pc = list(m.cabeza.parameters()) + list(m.norma.parameters())
    opt = torch.optim.AdamW([{"params": pl, "lr": lr}, {"params": pc, "lr": lr_cab}], weight_decay=0.01)
    pasos = epocas * len(carga)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[lr, lr_cab], total_steps=pasos, pct_start=0.1)
    esc = torch.amp.GradScaler()
    bce = nn.BCEWithLogitsLoss()
    m.train()
    t0 = time.time()
    for ep in range(epocas):
        tot, k = 0.0, 0
        for x, t in tqdm(carga, desc=f"LoRA epoca {ep + 1}", mininterval=60, file=sys.stdout):
            x, t = x.to(lora.DISP, non_blocking=True), t.to(lora.DISP)
            with torch.autocast("cuda", dtype=torch.float16):
                l = bce(m(x), t)
            opt.zero_grad(set_to_none=True)
            esc.scale(l).backward()
            esc.step(opt)
            esc.update()
            sched.step()
            tot += l.item(); k += 1
        print(f"epoca {ep + 1}: perdida {tot / k:.4f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    return m.eval()


@torch.no_grad()
def predecir(m, rutas, cond, lote=64, trabajadores=8):
    carga = torch.utils.data.DataLoader(Conjunto([(r, 0, cond) for r in rutas], m.prep, False),
                                        batch_size=lote, num_workers=trabajadores)
    out = []
    for x, _ in carga:
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.sigmoid(m(x.to(lora.DISP)).float()).cpu().numpy())
    return np.concatenate(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24000, help="imagenes de cada clase")
    ap.add_argument("--epocas", type=int, default=1)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-cab", type=float, default=1e-3)
    ap.add_argument("--rango", type=int, default=16)
    ap.add_argument("--desde", type=int, default=6)
    ap.add_argument("--capa", type=int, default=13)
    ap.add_argument("--nombre", default="lora_piloto")
    args = ap.parse_args()
    cfg = cargar_config()
    b = B.Banco(cargar_indice(cfg["datos"]["indice"]), cfg)
    ba = A.BancoAmpliado(b)
    filas = filas_entrenamiento(b, ba, args.n)
    print("entrenamiento:", len(filas), "imagenes", flush=True)
    t0 = time.time()
    m = entrenar(filas, args.epocas, args.lote, args.lr, args.lr_cab, args.rango, args.desde, args.capa)
    estado = {k: v.detach().cpu() for k, v in m.named_parameters() if v.requires_grad}
    (RAIZ / "modelos").mkdir(exist_ok=True)
    torch.save({"args": vars(args), "estado": estado}, RAIZ / "modelos" / f"{args.nombre}.pt")
    probs = {}
    for g, (rutas, y) in grupos_validacion(ba).items():
        for c, cc in COND_VAL.items():
            probs[f"{g}|{c}"] = predecir(m, rutas, cc[y])
    (RAIZ / "resultados" / "f1").mkdir(parents=True, exist_ok=True)
    np.savez(RAIZ / "resultados" / "f1" / f"{args.nombre}_val.npz", **probs)
    for c in COND_VAL:
        r = np.mean([np.mean(probs[f"rv|{c}"] < 0.5), np.mean(probs[f"act|{c}"] < 0.5)])
        f = np.mean(np.r_[probs[f"nf_vistas|{c}"], probs[f"nf_nuevas|{c}"]] >= 0.5)
        print(f"{c}: reales bien {r:.4f} (rv {np.mean(probs[f'rv|{c}'] < 0.5):.4f}), falsas bien {f:.4f}", flush=True)
    print(f"FIN {(time.time() - t0) / 60:.1f} min", flush=True)
