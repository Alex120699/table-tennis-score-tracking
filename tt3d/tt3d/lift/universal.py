"""La red «primero 3D» única: se entrena una sola vez y vale para cualquier partido.

    python -m tt3d.lift.universal --out runs/universal/lift.pt

Como ``train.py``, pero cada jugada se ve desde una cámara al azar (alrededor de toda la mesa) y la red recibe dónde
está la mesa en la imagen (los 6 clics). El ruido se aplica en la GPU, por lotes: un solo proceso y poca memoria.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from ..calib.table import TABLE_CLICK_WORLD, auto_zone
from ..geometry import Camera
from .net import POS_C, POS_S, LiftNet, save
from .synth import SynthCfg, rally, to_video
from .train import KIND, _score, focal, heat, peaks

W, H, SCALE = 3840, 2160, 2


def random_camera(rng) -> Camera:
    """Una cámara en trípode que ve la mesa entera, desde cualquier lado."""
    world = np.array(TABLE_CLICK_WORLD)
    while True:
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(2.8, 9)
        pos = np.array([r * np.sin(a), rng.uniform(1.1, 3.4), r * np.cos(a)])
        fwd = np.array([rng.normal(0, 0.35), 0.8 + rng.normal(0, 0.25), rng.normal(0, 0.45)]) - pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, [0, 1, 0])
        right /= np.linalg.norm(right)
        R = np.stack([right, np.cross(fwd, right), fwd])
        t = rng.normal(0, np.deg2rad(1.5))
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]]) @ R
        f = rng.uniform(2300, 4800)
        cam = Camera([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]], cv2.Rodrigues(R)[0], -R @ pos)
        uv = cam.project(world)
        span = np.ptp(uv[:4, 0]) / W
        if (uv > [40, 40]).all() and (uv < [W - 40, H - 40]).all() and 0.17 < span < 0.8:
            return cam


def cameras(n: int, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    cs = [random_camera(rng) for _ in range(n)]
    P = np.stack([c.K @ np.c_[c.R, c.tvec] for c in cs])
    P[:, :2] /= SCALE  # a píxeles de trabajo
    return dict(P=P.astype(np.float32), zone=np.array([auto_zone(c, W, H, SCALE) for c in cs], np.float32),
                table=np.stack([c.project(np.array(TABLE_CLICK_WORLD)) / SCALE for c in cs]).astype(np.float32))


def _gen(args):
    n, seed = args
    rng, cfg = np.random.default_rng(seed), SynthCfg(tails=True)
    P, E = [], []
    while len(P) < n:
        r = rally(cfg, rng)
        if r is None:
            continue
        pos, ev = to_video(*r, cfg, rng)
        if (ev > 0).sum() >= 2:
            P.append(pos)
            E.append(ev)
    return np.concatenate(P), np.concatenate(E), np.array([len(p) for p in P])


def make(out: Path, n: int, workers: int = 6, seed: int = 0) -> None:
    k = 24
    with ProcessPoolExecutor(workers) as ex:
        R = list(ex.map(_gen, [(n // k + (i < n % k), seed * 1000 + i) for i in range(k)]))
    np.savez(out, pos=np.concatenate([r[0] for r in R]), ev=np.concatenate([r[1] for r in R]),
             off=np.concatenate([[0], np.cumsum(np.concatenate([r[2] for r in R]))]))


class Batches:
    """Lotes en la GPU: recorte, cámara al azar, proyección y ruido del detector (el de ``data.py``)."""

    def __init__(self, npz, cams: dict, max_len: int = 512):
        with np.load(npz) as z:  # cada z[...] vuelve a leer el fichero: una vez y basta
            d = {k: z[k] for k in ("pos", "ev", "off")}
        self.pos, self.ev = torch.from_numpy(d["pos"]).cuda(), torch.from_numpy(d["ev"]).cuda()
        self.off = torch.from_numpy(d["off"]).cuda()
        self.first = torch.from_numpy(np.array([np.nonzero(d["ev"][a:b])[0][0] for a, b in zip(d["off"], d["off"][1:])])).cuda()
        self.P, self.zone, self.table = (torch.from_numpy(cams[k]).cuda() for k in ("P", "zone", "table"))
        self.n, self.max_len = len(d["off"]) - 1, max_len

    def __call__(self, i: torch.Tensor, g: torch.Generator):
        B, dev = len(i), i.device
        U = lambda a, b, *s: a + (b - a) * torch.rand(B, *s, device=dev, generator=g)
        N = lambda *s: torch.randn(B, *s, device=dev, generator=g)
        a, n, f0 = self.off[i], self.off[i + 1] - self.off[i], self.first[i]
        # principio: antes del lanzamiento, durante él, recién sacado o (seguimiento partido) en mitad del punto
        u = U(0, 1)
        st = torch.where(u < 0.5, U(0, 1) * f0, torch.where(u < 0.72, f0 + U(0, 8), torch.where(u < 0.85, 0 * u, U(0, 0.7) * n)))
        st = torch.minimum(st.long(), n - 8)
        en = torch.where(U(0, 1) < 0.15, st + 8 + (U(0, 1) * (n - st - 8)).long(), n)
        long = (en - st - self.max_len).clamp(min=0)
        st = st + (U(0, 1) * (long + 1)).long().clamp(max=long)
        T = int((en - st).clamp(max=self.max_len).max())
        t = torch.arange(T, device=dev)[None]
        inside = t < (en - st)[:, None]
        k = (a[:, None] + st[:, None] + t).clamp(max=len(self.ev) - 1)
        pos, ev = self.pos[k], self.ev[k].long() * inside
        ok = torch.isfinite(pos).all(-1) & inside
        pos = torch.where(ok[..., None], pos, 0.0)
        c = (U(0, 1) * len(self.P)).long()
        q = torch.einsum("bij,btj->bti", self.P[c, :, :3], pos) + self.P[c, None, :, 3]
        uv, z = q[..., :2] / q[..., 2:].clamp(min=0.1), self.zone[c][:, None]
        in_zone = lambda p: (p >= z[..., :2]).all(-1) & (p < z[..., :2] + z[..., 2:]).all(-1)
        vis = ok & (q[..., 2] > 0.1) & in_zone(uv)
        table = self.table[c]
        ctr = table[:, :4].mean(1, keepdim=True)
        s = (table[:, :4] - ctr).norm(dim=-1).mean(1)[:, None, None]
        # huecos en ráfagas: cadena de Markov resuelta sin bucle (última vez que se fuerza ver / no ver)
        vel = torch.zeros_like(uv)
        vel[:, 1:] = (uv[:, 1:] - uv[:, :-1]) * (ok[:, 1:] & ok[:, :-1])[..., None]
        hard = U(0, 1, 1) < 0.2  # detector que ve poco la bola
        p0, stay = torch.where(hard, U(0.1, 0.4, 1), U(0.01, 0.15, 1)), U(0.3, 0.85, 1)
        hit = F.max_pool1d((ev == 1).float()[:, None], 7, 1, 3)[:, 0]
        p = torch.minimum(p0 + U(0, 0.5, 1) * hit + U(0, 0.03, 1) * (vel.norm(dim=-1) - 12).clamp(min=0), stay)
        r = U(0, 1, T)
        lost, seen = r < p, r >= stay
        last = lambda m: torch.where(m, t + 1, 0).cummax(1).values
        vis = vis & ~(last(lost) > last(seen))
        # un jugador que tapa la bola: una caja en la imagen que se mueve despacio
        j = (U(0, 1) * (en - st).clamp(max=T)).long().clamp(max=T - 1)
        at = uv[torch.arange(B, device=dev), j][:, None] + N(1, 2) * 0.15 * s + N(1, 2) * 0.004 * s * (t - j[:, None])[..., None]
        box = torch.stack([U(0.05, 0.25, 1), U(0.1, 0.5, 1)], -1) * s
        vis = vis & ~(((uv - at).abs() < box).all(-1) & (U(0, 1, 1) < 0.3))
        # temblor, estela y valores atípicos
        streak = U(0, 0.6, 1, 1) * (2 * torch.rand(B, T, 1, device=dev, generator=g) - 1)
        obs = uv + N(T, 2) * U(0.4, 2.5, 1, 1) + vel * streak
        out = (U(0, 1, T) < U(0, 0.06, 1)) & inside
        far = z[..., :2] + z[..., 2:] * torch.rand(B, T, 2, device=dev, generator=g)
        wrong = torch.where((U(0, 1, T) < 0.5)[..., None], far, uv + 40 * N(T, 2))
        obs, vis = torch.where(out[..., None], wrong, obs), vis | (out & in_zone(wrong))
        end = torch.where(vis, t, -1).amax(1) + (U(0, 20)).long() + 1  # se acaba poco después de dejar de verla
        pad = ~(inside & (t < end.clamp(min=8)[:, None]))
        # entradas (``net.features_table``), con los clics de la mesa algo movidos
        table = table + N(6, 2) * U(0, 4, 1, 1)
        ctr = table[:, :4].mean(1, keepdim=True)
        s = (table[:, :4] - ctr).norm(dim=-1).mean(1)[:, None, None]
        nuv = (obs - ctr) / s
        both = vis[:, 1:] & vis[:, :-1]
        d = torch.zeros_like(nuv)
        d[:, 1:] = (nuv[:, 1:] - nuv[:, :-1]) * both[..., None] * 10
        x = torch.cat([nuv * vis[..., None], vis[..., None].float(), d, ((table - ctr) / s).flatten(1)[:, None].expand(B, T, 12)], -1)
        y = (pos - pos.new_tensor(POS_C)) / pos.new_tensor(POS_S)
        return x * ~pad[..., None], y, ok & ~pad, ev * ~pad, pad


@torch.no_grad()
def validate(net, data: Batches, idx, batch: int = 128) -> dict:
    net.eval()
    g, err, tot = torch.Generator("cuda").manual_seed(5), [], np.zeros((2, 3))
    for k in range(0, len(idx), batch):
        x, y, ok, ev, pad = data(idx[k:k + batch], g)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p, lg = net(x, pad)
        err.append(((p.float() - y) * y.new_tensor(POS_S)).norm(dim=-1)[ok & (x[..., 2] > 0)].cpu())
        pr, E, n = torch.sigmoid(lg.float()).cpu().numpy(), ev.cpu().numpy(), (~pad).sum(1).cpu().numpy()
        for i in range(len(n)):
            true, pred = [(int(t), KIND[int(E[i, t])]) for t in np.nonzero(E[i])[0]], [(f, q) for f, q, _ in peaks(pr[i, :n[i]])]
            tot[0] += _score(pred, true)
            tot[1] += _score([e for e in pred if e[1] == "hit"], [e for e in true if e[1] == "hit"])
    net.train()
    f1 = lambda v: round(2 * v[0] / max(1, 2 * v[0] + v[1] + v[2]), 3)
    return dict(err_cm=round(float(torch.cat(err).median()) * 100, 1), ev_f1=f1(tot[0]), hit_f1=f1(tot[1]))


def train(npz, out, epochs: int, batch: int = 64, lr: float = 5e-4, n_val: int = 2000, n_cams: int = 6000, log=print):
    torch.backends.cuda.matmul.allow_tf32 = True
    t0 = time.time()
    data = Batches(npz, cameras(n_cams))
    val = Batches.__new__(Batches)
    val.__dict__.update(data.__dict__)
    v = cameras(400, seed=999)  # la validación, con cámaras que no ha visto
    val.P, val.zone, val.table = (torch.from_numpy(v[k]).cuda() for k in ("P", "zone", "table"))
    idx = torch.arange(data.n, device="cuda")
    net = LiftNet(d=256, layers=6, heads=8, n_feat=17).cuda()
    steps = (data.n - n_val) // batch
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * steps, pct_start=0.05)
    g = torch.Generator("cuda").manual_seed(1)
    log(f"  {data.n - n_val} jugadas, {n_cams} cámaras, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} M parámetros "
        f"({time.time() - t0:.0f} s)", flush=True)
    for ep in range(epochs):
        order, tot = idx[n_val:][torch.randperm(data.n - n_val, device="cuda", generator=g)], torch.zeros(2, device="cuda")
        for k in range(steps):
            x, y, ok, ev, pad = data(order[k * batch:(k + 1) * batch], g)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                p, lg = net(x, pad)
            m = ok.float()
            l_pos = (F.smooth_l1_loss(p.float(), y, reduction="none", beta=0.05).sum(-1) * m).sum() / m.sum()
            l_ev = focal(lg, heat(ev), (~pad).float())
            opt.zero_grad(set_to_none=True)
            (l_pos + l_ev).backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += torch.stack([l_pos.detach(), l_ev.detach()])
            if ep == 0 and k == 200:
                log(f"  200 pasos en {time.time() - t0:.0f} s de {steps} por época", flush=True)
        msg = f"  época {ep + 1}/{epochs}: pos {tot[0] / steps:.4f} eventos {tot[1] / steps:.4f} ({time.time() - t0:.0f} s)"
        if ep % 3 == 2 or ep == epochs - 1:
            msg += f" · val {validate(net, val, idx[:n_val])}"
            save(net, out, dict(epochs=ep + 1, cams=n_cams))
        log(msg, flush=True)
    return net


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--epochs", type=int, default=18)
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    npz = out.with_name("synth.npz")
    if not npz.exists():
        t = time.time()
        make(npz, a.n)
        print(f"  {a.n} jugadas en {time.time() - t:.0f} s", flush=True)
    train(npz, out, a.epochs)
