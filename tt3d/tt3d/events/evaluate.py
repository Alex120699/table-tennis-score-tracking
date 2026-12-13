"""Eventos automáticos (cinemática + elección 3D) frente a las marcas manuales de ``tt3d annotate``.

    tt3d eval-events configs/PARTIDO.match.yaml --run runs/PARTIDO [--tol 1 2]

Numeración: las marcas están en fotogramas del contenedor (los del vídeo ligero, igual que los del 4K) y las
detecciones también (desde que ``io/stream.nvdec_lag`` corrige el primer fotograma que NVDEC se salta en VP9).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def _one(args):
    cfg_path, run_dir, pid, tols = args
    from ..ball.link import link
    from ..ball.physics import Physics
    from ..ball.rally import Event, select_events
    from ..calib.table import calibrate
    from ..config import PhysicsCfg
    from ..io.stream import stream_info
    from ..segment.points import load_match_config
    from .annotate import score_events
    from .kinematics import detect
    run_dir = Path(run_dir)
    cfg = load_match_config(cfg_path)
    info = stream_info(cfg.video)
    cam, _ = calibrate(cfg.calibration, info.width, info.height)
    phys = Physics(PhysicsCfg(), info.fps)
    det = json.loads((run_dir / f"detections_{Path(cfg.ball_model).stem}.json").read_text())["detections"]
    det = {int(k): v for k, v in det.items()}
    man = json.loads((run_dir / "annotate" / "events_manual.json").read_text())[pid]["events"]
    p = {q["id"]: q for q in json.loads((run_dir / "points.json").read_text())["points"]}[int(pid)]
    m = link(det, p["f_start"] - 30, p["f_end"] + 30)[0]
    s = cfg.zone.scale
    obs = {f: (v[0] * s, v[1] * s) for f, v in m.frames.items()}
    t = time.time()
    _, fit = select_events(cam, phys, obs, [Event(e.f, e.kind) for e in detect(obs, cam, info.height)])
    last = max(e["f"] for e in man)
    auto = [e for e in fit.events if e["f"] <= last + 3]  # tras la última marca ya no se marcó nada
    lag = [a["f"] - mm["f"] for mm in man for a in auto
           if {"G": "hit", "B": "bounce", "R": "net"}[mm["kind"]] == a["kind"] and abs(a["f"] - mm["f"]) <= 2]
    return dict(id=pid, seconds=round(time.time() - t), scores={t_: score_events(man, auto, t_) for t_ in tols},
                px_median=float(np.median(list(fit.px_err.values()))), lag=lag,
                manual=[(e["f"], e["kind"]) for e in man],
                auto=[(e["f"], {"hit": "G", "bounce": "B", "net": "R"}[e["kind"]]) for e in auto])


def evaluate(cfg_path, run_dir, tols=(1, 2), workers: int = 7, log=print) -> dict:
    run_dir = Path(run_dir)
    man = json.loads((run_dir / "annotate" / "events_manual.json").read_text())
    ids = sorted((k for k, v in man.items() if v.get("events")), key=int)
    rows = []
    with ProcessPoolExecutor(min(workers, len(ids))) as ex:
        for r in ex.map(_one, [(str(cfg_path), str(run_dir), k, tuple(tols)) for k in ids]):
            rows.append(r)
            log(f"punto {r['id']} ({r['seconds']} s, {r['px_median']:.1f} px): "
                + " · ".join(f"±{t}: F1 {s['f1']}" for t, s in r["scores"].items()))
            log("   marcas    " + " ".join(f"{k}{f}" for f, k in r["manual"]))
            log("   automático " + " ".join(f"{k}{f}" for f, k in r["auto"]))
    out = {}
    for t in tols:
        tot = {k: sum(r["scores"][t][k] for r in rows) for k in ("tp", "fp", "fn")}
        p, rc = tot["tp"] / max(1, tot["tp"] + tot["fp"]), tot["tp"] / max(1, tot["tp"] + tot["fn"])
        out[t] = dict(tot, precision=round(p, 3), recall=round(rc, 3), f1=round(2 * p * rc / max(1e-9, p + rc), 3))
        log(f"TOTAL ±{t}: {out[t]}")
    lag = [x for r in rows for x in r["lag"]]
    if lag:
        log("desfase automático − marca (eventos emparejados a ±2): "
            + ", ".join(f"{d:+d}: {lag.count(d)}" for d in range(-2, 3)))
    return dict(total=out, points=rows)
