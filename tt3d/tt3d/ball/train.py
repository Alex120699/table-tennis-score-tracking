"""Entrenamiento y evaluación del detector de bola (``net.BallNet``) en la GPU."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import BallDataset, focal_loss, load_triplet
from .net import BallNet, peaks


def _loss(out, hm, off, has, mask):
    l_hm = focal_loss(out[:, 0], hm, mask)
    idx = has > 0
    if idx.any():
        o = out[idx, 1:3].float()
        t = off[idx]
        ix, iy = t[:, 2].long(), t[:, 3].long()
        b = torch.arange(len(t), device=o.device)
        l_off = F.l1_loss(o[b, :, iy, ix], t[:, :2])
    else:
        l_off = out.sum() * 0
    return l_hm + l_off, l_hm.item(), l_off.item()


def train(root, out_path, epochs: int = 40, batch: int = 24, lr: float = 2e-3, workers: int = 10,
          init: str | None = None, log=print) -> dict:
    root, out_path = Path(root), Path(out_path)
    dev = "cuda"
    ds = BallDataset(root, train=True)
    dl = torch.utils.data.DataLoader(ds, batch, shuffle=True, num_workers=workers, drop_last=True,
                                     persistent_workers=workers > 0, pin_memory=True)
    net = BallNet().to(dev).to(memory_format=torch.channels_last)
    if init:
        net.load_state_dict(torch.load(init, map_location=dev, weights_only=False)["model"])
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * len(dl)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler()
    log(f"  entrenamiento: {len(ds)} muestras/época ({len(ds.pos)} positivos), {epochs} épocas")
    t0 = time.time()
    hist = []
    for ep in range(epochs):
        net.train()
        tot = np.zeros(2)
        for x, hm, off, has, mask in dl:
            x = x.to(dev, non_blocking=True).to(memory_format=torch.channels_last)
            hm, off, has, mask = (t.to(dev, non_blocking=True) for t in (hm, off, has, mask))
            with torch.autocast("cuda", torch.float16):
                out = net(x)
            loss, a, b = _loss(out, hm, off, has, mask)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += (a, b)
        hist.append((tot / len(dl)).round(4).tolist())
        if ep % 5 == 4 or ep == epochs - 1:
            log(f"  época {ep + 1}: pérdida mapa {hist[-1][0]:.4f}, desplazamiento {hist[-1][1]:.4f} "
                f"({time.time() - t0:.0f} s)")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(model=net.state_dict(), ch=(16, 32, 64, 96, 128), zone=json.loads(
        (root / "labels.json").read_text())["zone"]), out_path)
    return dict(train_s=round(time.time() - t0, 1), loss=hist)


def _pad16(x: torch.Tensor) -> torch.Tensor:
    H, W = x.shape[-2:]
    return F.pad(x, (0, (-W) % 16, 0, (-H) % 16))


@torch.inference_mode()
def evaluate(net, root, thr: float = 0.3, tol: float = 5.0) -> dict:
    """Sobre la parte de validación (fotograma completo de la zona): de los positivos autoetiquetados, cuántos
    tienen el máximo principal a ≤ ``tol`` px (recall frente a etiquetas de alta precisión), error en px y
    cuántos negativos difíciles se detectan como bola (a ≤ ``tol`` px de ellos)."""
    root = Path(root)
    lab = json.loads((root / "labels.json").read_text())
    split = lab["split_frame"]
    pos = {int(f): p for f, p in lab["pos"].items() if int(f) >= split}
    neg = {int(f): ps for f, ps in lab["neg"].items() if int(f) >= split}
    fr = root / "frames"

    def run(f):
        x = torch.from_numpy(load_triplet(fr, f)).cuda().permute(2, 0, 1)[None].float() / 255
        with torch.autocast("cuda", torch.float16):
            return peaks(net(_pad16(x)), thr)[0]

    hit, err, fp_other = 0, [], 0
    for f, (x, y) in pos.items():
        pk = run(f)
        d = [math.hypot(px - x, py - y) for px, py, _ in pk]
        if d and min(d) <= tol:
            hit += 1
            err.append(min(d))
        fp_other += sum(1 for v in d if v > tol)
    neg_hit = 0
    for f, ps in neg.items():
        pk = run(f)
        neg_hit += any(math.hypot(px - x, py - y) <= tol for x, y in ps for px, py, _ in pk)
    return dict(val_pos=len(pos), recall=round(hit / max(1, len(pos)), 4),
                err_px_median=round(float(np.median(err)), 2) if err else None,
                other_peaks_on_pos_frames=fp_other, val_neg=len(neg),
                neg_detected=round(neg_hit / max(1, len(neg)), 4))
