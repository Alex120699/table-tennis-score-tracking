"""Ajuste genérico de un peloteo: con observaciones sintéticas se recuperan los eventos en 3D."""
from pathlib import Path

import numpy as np

from tt3d.ball.physics import Physics
from tt3d.ball.rally import Event, fit_rally
from tt3d.calib.table import calibrate
from tt3d.config import PhysicsCfg, load_config

CFG = Path(__file__).resolve().parents[1] / "configs" / "IMG_4660.yaml"


def test_hit_bounce_hit_bounce_is_recovered():
    cam, _ = calibrate(load_config(CFG).calibration, 3840, 2160)
    ph = Physics(PhysicsCfg(), 60.0)
    top = ph.top
    truth = {100: np.array([0.3, 1.0, -1.7]), 125: np.array([-0.2, top, 0.6]),
             140: np.array([-0.4, 1.05, 1.6]), 170: np.array([0.1, top, -0.8])}
    ev = sorted(truth)
    obs = {}
    for a, b in zip(ev, ev[1:]):
        tr, _ = ph.fly(truth[a], ph.shoot(truth[a], truth[b], b - a), b - a)
        for i, p in enumerate(tr):
            obs[a + i] = cam.project(p)[0]
    rng = np.random.default_rng(0)
    obs = {f: v + rng.normal(0, 1.5, 2) for f, v in obs.items() if f % 7}  # ruido y huecos
    kinds = {100: "hit", 125: "bounce", 140: "hit", 170: "bounce"}
    r = fit_rally(cam, ph, obs, [Event(f, kinds[f]) for f in ev], spin=None)  # datos sin efecto
    got = {e["f"]: np.array(e["pos"]) for e in r.events}
    for f in ev:
        # un golpe en un extremo del peloteo solo lo fija un vuelo: su profundidad es menos precisa
        tol = 0.15 if f in (ev[0], ev[-1]) else 0.06
        assert np.linalg.norm(got[f] - truth[f]) < tol, (f, got[f], truth[f])
    assert np.median(list(r.px_err.values())) < 3
