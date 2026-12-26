"""``LiftNet`` sobre la trayectoria seguida de un punto real: 3D por fotograma y eventos."""
from __future__ import annotations

import numpy as np
import torch

from .net import N_FEAT, POS_C, POS_S, features, features_table
from .train import peaks


@torch.no_grad()
def lift_chain(net, frames: dict, thr: float = 0.3, table=None):
    """frames: {f: (u, v)} en píxeles de trabajo (1080p), la cadena de ``ball.link``. ``table``: los 6 puntos de la mesa
    en esos mismos píxeles, que necesita la red única. Devuelve
    (eventos [(f, tipo, prob)], {f: xyz}, prob (T, 3), f0)."""
    fs = sorted(frames)
    f0, f1 = fs[0], fs[-1]
    T = f1 - f0 + 1
    uv = np.full((T, 2), np.nan, np.float32)
    vis = np.zeros(T, bool)
    for f, p in frames.items():
        uv[f - f0], vis[f - f0] = p[:2], True
    x = torch.from_numpy(features(uv, vis) if net.n_feat == N_FEAT else features_table(uv, vis, table))[None].cuda()
    p, lg = net(x)
    pos = p[0].float().cpu().numpy() * POS_S + POS_C
    prob = torch.sigmoid(lg[0].float()).cpu().numpy()
    ev = [(f0 + t, k, pr) for t, k, pr in peaks(prob, thr)]
    return ev, {f0 + t: pos[t] for t in range(T)}, prob, f0


def evaluate_points(net, cfg_path, run_dir, thr: float = 0.3, tols=(1, 2), log=print) -> dict:
    """Eventos de la red frente a las marcas manuales (como ``tt3d eval-events``) y reproyección de su 3D."""
    import json
    from pathlib import Path

    from ..ball.link import link
    from ..calib.table import calibrate
    from ..events.annotate import score_events
    from ..io.stream import stream_info
    from ..segment.points import load_match_config
    run_dir = Path(run_dir)
    cfg = load_match_config(cfg_path)
    info = stream_info(cfg.video)
    cam, _ = calibrate(cfg.calibration, info.width, info.height)
    det = {int(k): v for k, v in json.loads((run_dir / f"detections_{Path(cfg.ball_model).stem}.json").read_text())
           ["detections"].items()}
    man = json.loads((run_dir / "annotate" / "events_manual.json").read_text())
    pts = {q["id"]: q for q in json.loads((run_dir / "points.json").read_text())["points"]}
    tot = {t: dict(tp=0, fp=0, fn=0) for t in tols}
    rep = []
    for pid in sorted((k for k, v in man.items() if v.get("events")), key=int):
        p = pts[int(pid)]
        m = link(det, p["f_start"] - 30, p["f_end"] + 30)[0]
        ev, pos, _, _ = lift_chain(net, {f: v[:2] for f, v in m.frames.items()}, thr,
                                    np.asarray(cfg.calibration.image_points, float) / cfg.zone.scale)
        M = man[pid]["events"]
        last = max(e["f"] for e in M)
        A = [dict(f=f, kind=k) for f, k, _ in ev if f <= last + 3]
        sc = {t: score_events(M, A, t) for t in tols}
        for t in tols:
            for k in ("tp", "fp", "fn"):
                tot[t][k] += sc[t][k]
        obs = np.array([m.frames[f][:2] for f in sorted(m.frames)]) * cfg.zone.scale
        proj = cam.project(np.array([pos[f] for f in sorted(m.frames)]))
        e = np.linalg.norm(proj - obs, axis=1)
        rep.append(e)
        log(f"punto {pid}: " + " · ".join(f"±{t}: F1 {s['f1']}" for t, s in sc.items())
            + f" · reproyección {np.median(e):.1f} px (4K)")
        log("   marcas     " + " ".join(f"{e_['kind']}{e_['f']}" for e_ in M))
        log("   red        " + " ".join(f"{dict(hit='G', bounce='B', net='R')[k]}{f}" for f, k, _ in ev if f <= last + 3))
    out = {}
    for t in tols:
        s = tot[t]
        P, R = s["tp"] / max(1, s["tp"] + s["fp"]), s["tp"] / max(1, s["tp"] + s["fn"])
        out[t] = dict(s, precision=round(P, 3), recall=round(R, 3), f1=round(2 * P * R / max(1e-9, P + R), 3))
        log(f"TOTAL ±{t}: {out[t]}")
    e = np.concatenate(rep)
    log(f"reproyección del 3D de la red: mediana {np.median(e):.1f} px, p90 {np.percentile(e, 90):.1f} px (4K)")
    return out
