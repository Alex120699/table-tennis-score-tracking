"""Eventos por cinemática (paso 4) con un peloteo sintético proyectado con la cámara de IMG_4660."""
from pathlib import Path

import numpy as np
import pytest

from tt3d.ball.physics import Physics
from tt3d.ball.rally import Event, select_events
from tt3d.calib.table import calibrate
from tt3d.config import PhysicsCfg, load_config
from tt3d.events.kinematics import detect

CFG = Path(__file__).resolve().parents[1] / "configs" / "IMG_4660.yaml"


@pytest.fixture(scope="module")
def rally():
    cam, _ = calibrate(load_config(CFG).calibration, 3840, 2160)
    ph = Physics(PhysicsCfg(), 60.0)
    top = ph.top
    # saque (golpe, bote propio, bote contrario), resto, bote, golpe
    truth = [(100, "hit", [0.3, 1.0, -1.7]), (112, "bounce", [0.2, top, -0.7]), (135, "bounce", [-0.1, top, 0.8]),
             (150, "hit", [-0.3, 1.0, 1.75]), (180, "bounce", [0.25, top, -0.9]), (196, "hit", [0.5, 1.05, -1.9])]
    pts = [(f, np.array(p, float)) for f, _, p in truth]
    obs = {}
    for (a, pa), (b, pb) in zip(pts, pts[1:]):
        tr, _ = ph.fly(pa, ph.shoot(pa, pb, b - a), b - a)
        for i, p in enumerate(tr):
            obs[a + i] = cam.project(p)[0]
    tr, _ = ph.fly(pts[-1][1], np.array([0.0, 1.0, 6.0]), 15)
    for i, p in enumerate(tr):
        obs[196 + i] = cam.project(p)[0]
    tr, _ = ph.fly(pts[0][1], np.array([0.0, 2.0, 0.5]), 10, sign=-1)  # antes del saque: subida del lanzamiento
    for i, p in enumerate(tr):
        obs[100 - i] = cam.project(p)[0]
    rng = np.random.default_rng(1)
    obs = {f: v + rng.normal(0, 1.0, 2) for f, v in obs.items()}
    return cam, ph, obs, truth


def _match(found, truth, tol=2):
    ok = 0
    for f, k, _ in truth:
        ok += any(abs(e[0] - f) <= tol and e[1] == k for e in found)
    return ok


def test_kinematics_finds_all_bounces_and_hits(rally):
    cam, _, obs, truth = rally
    ev = detect(obs, cam, 2160)
    assert _match([(e.f, e.kind) for e in ev], truth) == len(truth)
    assert len(ev) <= len(truth) + 1


def test_selection_drops_a_fake_hit_over_the_table(rally):
    cam, ph, obs, truth = rally
    cand = [Event(f, k) for f, k, _ in truth] + [Event(124, "hit")]  # en pleno vuelo sobre la red
    ev, fit = select_events(cam, ph, obs, cand)
    assert _match([(e.f, e.kind) for e in ev], truth) == len(truth) and len(ev) == len(truth)
    assert np.median(list(fit.px_err.values())) < 3
