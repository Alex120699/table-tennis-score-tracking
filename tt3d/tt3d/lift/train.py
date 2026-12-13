"""Generación del conjunto sintético y entrenamiento de ``LiftNet`` en la GPU.

    tt3d lift-data configs/PARTIDO.match.yaml --out runs/PARTIDO/lift_synth.npz --n 100000
    tt3d lift-train runs/PARTIDO/lift_synth.npz --zone-from configs/PARTIDO.match.yaml --model runs/PARTIDO/lift.pt
"""
from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import SynthRallies, collate
from .net import LiftNet, save

KIND = {1: "hit", 2: "bounce", 3: "net"}


def _gen(args):
    cfg_path, n, seed = args
    from ..calib.table import calibrate
    from ..io.stream import stream_info
    from ..segment.points import load_match_config
    from .synth import make_dataset
    cfg = load_match_config(cfg_path)
    info = stream_info(cfg.video)
    cam, _ = calibrate(cfg.calibration, info.width, info.height)
    return make_dataset(cam, cfg.zone.zone, n, seed=seed, log=None)


def make(cfg_path, out, n: int, workers: int = 12, seed: int = 0, log=print):
    t = time.time()
    k = max(1, workers)
    parts = [(str(cfg_path), n // k + (i < n % k), seed * 1000 + i) for i in range(k)]
    with ProcessPoolExecutor(k) as ex:
        res = list(ex.map(_gen, parts))
    off = [0]
    for r in res:
        off += list(off[-1] + r["off"][1:])
    D = {key: np.concatenate([r[key] for r in res]) for key in ("pos", "uv", "vis", "ev")}
    np.savez(out, off=np.array(off), **D)
    log(f"  {n} peloteos, {len(D['ev'])} fotogramas en {time.time() - t:.0f} s: {out}")


def heat(ev, sigma: float = 1.0):
    """ev (B, T) → mapas (B, T, 3) con 1 en cada evento y gaussiana alrededor."""
    B, T = ev.shape
    t = torch.arange(T, device=ev.device, dtype=torch.float32)
    h = torch.zeros(B, T, 3, device=ev.device)
    for c in (1, 2, 3):
        b, f = torch.nonzero(ev == c, as_tuple=True)
        if len(b):
            g = torch.exp(-((t[None] - f[:, None].float()) ** 2) / (2 * sigma ** 2))  # (n, T)
            h[..., c - 1].index_reduce_(0, b, g, "amax", include_self=True)
    return h


def focal(logit, hm, valid, alpha=2.0, beta=4.0):
    p = torch.sigmoid(logit.float()).clamp(1e-4, 1 - 1e-4)
    pos = hm.ge(0.999).float()
    l = -((1 - p) ** alpha) * torch.log(p) * pos - ((1 - hm) ** beta) * (p ** alpha) * torch.log(1 - p) * (1 - pos)
    l = l * valid[..., None]
    return l.sum() / pos.sum().clamp(min=1)


def peaks(prob: np.ndarray, thr: float = 0.3, radius: int = 3) -> list[tuple[int, str, float]]:
    """prob (T, 3) → [(fotograma, tipo, prob)]: máximos locales por tipo y, entre tipos, el mayor a ±2."""
    cand = []
    for c in range(prob.shape[1]):
        p = prob[:, c]
        for t in np.nonzero(p >= thr)[0]:
            lo, hi = max(0, t - radius), t + radius + 1
            if p[t] == p[lo:hi].max():
                cand.append((int(t), KIND[c + 1], float(p[t])))
    cand.sort(key=lambda e: -e[2])
    keep = []
    for e in cand:
        if all(abs(e[0] - k[0]) > 2 for k in keep):
            keep.append(e)
    return sorted(keep)


def _score(pred, true, tol=2):
    used, tp = set(), 0
    for f, k in true:
        c = [(abs(g - f), j) for j, (g, kk) in enumerate(pred) if kk == k and j not in used and abs(g - f) <= tol]
        if c:
            used.add(min(c)[1])
            tp += 1
    return tp, len(pred) - tp, len(true) - tp


@torch.no_grad()
def validate(net, dl, thr=0.3):
    net.eval()
    err, errv, tot = [], [], np.zeros(3)
    for x, y, ok, ev, pad in dl:
        x, y, ok, ev, pad = x.cuda(), y.cuda(), ok.cuda(), ev.cuda(), pad.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, lg = net(x, pad)
        s = torch.tensor([0.8, 0.5, 1.5], device=x.device)
        d = ((p.float() - y) * s).norm(dim=-1)
        m = ok & ~pad
        err.append(d[m].cpu())
        errv.append(d[m & (x[..., 2] > 0)].cpu())
        pr = torch.sigmoid(lg.float()).cpu().numpy()
        for i in range(len(x)):
            n = int((~pad[i]).sum())
            e = ev[i, :n].cpu().numpy()
            true = [(int(t), KIND[int(e[t])]) for t in np.nonzero(e)[0]]
            pred = [(f, k) for f, k, _ in peaks(pr[i, :n], thr)]
            tot += _score(pred, true)
    err, errv = torch.cat(err).numpy(), torch.cat(errv).numpy()
    tp, fp, fn = tot
    P, R = tp / max(1, tp + fp), tp / max(1, tp + fn)
    net.train()
    return dict(err_cm_median=round(float(np.median(err)) * 100, 1), err_cm_p90=round(float(np.percentile(err, 90)) * 100, 1),
                err_vis_cm_median=round(float(np.median(errv)) * 100, 1),
                ev_precision=round(P, 3), ev_recall=round(R, 3), ev_f1=round(2 * P * R / max(1e-9, P + R), 3))


def train(npz, zone, out, epochs: int = 30, batch: int = 64, lr: float = 5e-4, n_val: int = 2000, workers: int = 8,
          w_ev: float = 1.0, log=print):
    torch.backends.cuda.matmul.allow_tf32 = True
    full = SynthRallies(npz, zone)
    n = len(full)
    idx = np.arange(n)
    tr = torch.utils.data.Subset(full, idx[n_val:])
    va = torch.utils.data.Subset(SynthRallies(npz, zone, seed=12345), idx[:n_val])
    dl = torch.utils.data.DataLoader(tr, batch, shuffle=True, num_workers=workers, collate_fn=collate,
                                     drop_last=True, persistent_workers=True)
    dv = torch.utils.data.DataLoader(va, batch, num_workers=0, collate_fn=collate)  # se valida pocas veces
    net = LiftNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(dl), pct_start=0.05)
    log(f"  {len(tr)} peloteos de entrenamiento, {n_val} de validación, "
        f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parámetros")
    t0 = time.time()
    for ep in range(epochs):
        lp = le = 0.0
        for x, y, ok, ev, pad in dl:
            x, y, ok, ev, pad = x.cuda(), y.cuda(), ok.cuda(), ev.cuda(), pad.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, lg = net(x, pad)
            m = (ok & ~pad).float()
            l_pos = (F.smooth_l1_loss(p.float(), y, reduction="none", beta=0.05).sum(-1) * m).sum() / m.sum()
            l_ev = focal(lg, heat(ev), (~pad).float())
            loss = l_pos + w_ev * l_ev
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            lp += l_pos.item()
            le += l_ev.item()
        msg = f"  época {ep + 1}: pos {lp / len(dl):.4f} eventos {le / len(dl):.4f} ({time.time() - t0:.0f} s)"
        if ep % 5 == 4 or ep == epochs - 1:
            msg += " · val " + str(validate(net, dv))
            save(net, out, dict(epochs=ep + 1, npz=str(npz)))
        log(msg)
    return net
