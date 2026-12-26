"""Derecha o revés a partir del esqueleto (los 133 puntos que ya guarda el 3D), sin mirar la imagen.

    tt3d\\.venv\\Scripts\\python.exe strokes_pose.py build   # → data/strokes/pose.npz
    tt3d\\.venv\\Scripts\\python.exe strokes_pose.py eval    # deja fuera un partido cada vez y mide
    tt3d\\.venv\\Scripts\\python.exe strokes_pose.py train   # entrena con todos

La red y la preparación del esqueleto están en ``tt3d/tt3d/pose/stroke_side.py``, que es quien la usa al analizar un partido.
"""

from __future__ import annotations

import json
import sys

import numpy as np

from strokes import OUT, RUNS, camera
from tt3d.pose.stroke_side import JOINTS, MODEL, WIN, body_frame, clip_of, facing, features, make, predict


def build() -> None:
    from tt3d.pose.players3d import table_sides, tracks_for_point
    hits = json.loads((OUT / "index.json").read_text(encoding="utf-8"))
    ids, X, face = [], [], []
    for m in sorted({h["match"] for h in hits}):
        cam, scale = camera(RUNS / str(m))
        look = {k: facing(cam, z) for k, z in table_sides(cam).items()}
        for p in sorted({h["point"] for h in hits if h["match"] == m}):
            D, sel = tracks_for_point(RUNS / str(m), p, cam, scale)
            for h in (h for h in hits if h["match"] == m and h["point"] == p):
                idx = np.asarray(sel[h["side"]])
                ids.append(h["id"])
                X.append(clip_of(D, idx, h["f"]))
                face.append(look[h["side"]])
        print(m, len(ids), flush=True)
    np.savez_compressed(OUT / "pose.npz", ids=np.array(ids), x=np.stack(X), face=np.array(face, np.float32))


def fit(P, y, seed: int, epochs: int = 60):
    import torch
    torch.manual_seed(seed)
    n = len(y)
    net = make(P.shape[2] * 10).to(P.device)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    steps = epochs * (n // 32)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    w = (n / (3 * torch.bincount(y, minlength=3).float())).sqrt()
    net.train()
    for _ in range(epochs):
        order = torch.randperm(n, device=P.device)
        for i in range(n // 32):
            k = order[i * 32:(i + 1) * 32]
            start = torch.randint(0, P.shape[1] - WIN + 1, (32,), device=P.device)
            x = P[k[:, None], start[:, None] + torch.arange(WIN, device=P.device)]
            a = (torch.rand(32, 1, 1, device=P.device) - 0.5) * 0.9          # la cámara y el jugador pueden estar algo girados
            c, s = a.cos(), a.sin()
            x = torch.stack([x[..., 0] * c - x[..., 2] * s, x[..., 1], x[..., 0] * s + x[..., 2] * c], -1)
            x = x * (0.85 + 0.3 * torch.rand(32, 1, 1, 3, device=P.device)) + 0.02 * torch.randn_like(x)
            loss = torch.nn.functional.cross_entropy(net(body_frame(x)), y[k], w, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return net.eval()


def dataset():
    import torch
    from strokes_net import labels
    d = np.load(OUT / "pose.npz")
    hits = {h["id"]: h for h in json.loads((OUT / "index.json").read_text(encoding="utf-8"))}
    hits = [hits[i] for i in d["ids"]]
    lab = labels()
    P = features(d["x"], d["face"], np.array([h["hand"] == "L" for h in hits]))
    return hits, torch.from_numpy(P).cuda(), np.array([lab.get(h["id"], -1) for h in hits], np.int64)


def fold(m: int, seeds: int = 5) -> None:
    """Entrena sin el partido ``m`` y predice sus golpes."""
    import torch
    hits, P, y = dataset()
    match = np.array([h["match"] for h in hits])
    tr, te = np.flatnonzero((match != m) & (y >= 0)), np.flatnonzero(match == m)
    ty = torch.from_numpy(y[tr]).cuda()
    pred = (sum(predict(fit(P[tr], ty, s), P[te]) for s in range(seeds)) / seeds).cpu().numpy()
    (OUT / f"fold_{m}.json").write_text(json.dumps({hits[i]["id"]: [round(float(v), 3) for v in p] for i, p in zip(te, pred)}), encoding="utf-8")


def evaluate() -> None:
    """Un proceso por partido, a la vez; al acabar junta y mide."""
    import subprocess
    hits, _, y = dataset()
    matches = sorted({h["match"] for h in hits})
    jobs = [subprocess.Popen([sys.executable, "-X", "utf8", __file__, "fold", str(m)]) for m in matches]
    if any([j.wait() for j in jobs]):
        raise SystemExit("Ha fallado algún partido")
    pred = {}
    for m in matches:
        pred |= json.loads((OUT / f"fold_{m}.json").read_text(encoding="utf-8"))
        (OUT / f"fold_{m}.json").unlink()
    report(hits, y, np.array([pred[h["id"]] for h in hits]))
    (OUT / "predicciones.json").write_text(json.dumps(pred), encoding="utf-8")


def train(seeds: int = 5) -> None:
    import torch
    hits, P, y = dataset()
    k = np.flatnonzero(y >= 0)
    ty = torch.from_numpy(y[k]).cuda()
    torch.save([fit(P[k], ty, s).cpu().state_dict() for s in range(seeds)], MODEL)
    print(f"Entrenado con {len(k)} golpes → {MODEL.name}")


def report(hits, y, pred) -> None:
    match, who = np.array([h["match"] for h in hits]), np.array([h["name"] for h in hits])
    serve = np.array([bool(h["serve"]) for h in hits])
    fb = (y == 0) | (y == 1)
    ok = pred[:, :2].argmax(1) == y
    for title, g in [(f"partido {m}", match == m) for m in np.unique(match)] + [(n, who == n) for n in np.unique(who)] + [("saques", serve), ("resto", ~serve), ("TOTAL", serve | True)]:
        k = fb & g
        base = max(np.mean(y[k] == 0), np.mean(y[k] == 1))
        print(f"{title}: {ok[k].sum()}/{k.sum()} = {ok[k].mean():.1%} (lo más común {base:.0%})")
    is_no = pred.argmax(1) == 2
    print(f"no-golpes encontrados {is_no[y == 2].sum()}/{(y == 2).sum()}; golpes tomados por no-golpe {is_no[fb].sum()}/{fb.sum()}")


if __name__ == "__main__":
    if sys.argv[1] == "fold":
        fold(int(sys.argv[2]))
    else:
        {"build": build, "eval": evaluate, "train": train}[sys.argv[1]]()
