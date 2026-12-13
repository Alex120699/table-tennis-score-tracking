"""Calibración por clics: el orden de las esquinas (sentido horario, empezando por cualquiera) se resuelve solo."""
from pathlib import Path

import numpy as np
import pytest

from tt3d.calib.clicker import CORNERS_CW, NET_TOPS, solve
from tt3d.calib.table import calibrate
from tt3d.config import load_config

CFG = Path(__file__).resolve().parents[1] / "configs" / "IMG_4660.yaml"


@pytest.fixture(scope="module")
def cam():
    c, _ = calibrate(load_config(CFG).calibration, 3840, 2160)
    return c


def _clicks(cam, start, hide=None, ccw=False):
    img = cam.project(CORNERS_CW + NET_TOPS)
    corners = [img[(start + i) % 4].tolist() for i in range(4)]
    if ccw:
        corners = corners[::-1]
    nets = sorted(img[4:].tolist())  # izquierda y derecha según la imagen
    pts = corners + nets
    if hide is not None:
        pts[hide] = None
    return pts


@pytest.mark.parametrize("start", range(4))
@pytest.mark.parametrize("ccw", [False, True])
def test_any_starting_corner_and_direction_gives_the_same_camera(cam, start, ccw):
    c, info, _ = solve(_clicks(cam, start, ccw=ccw), 3840, 2160)
    assert info["mean_error_px"] < 1
    assert np.allclose(c.center, cam.center, atol=0.05)


def test_a_hidden_corner_is_allowed(cam):
    c, info, cfg = solve(_clicks(cam, 1, hide=2), 3840, 2160)
    assert len(cfg.image_points) == 5 and info["mean_error_px"] < 1
    assert np.allclose(c.center, cam.center, atol=0.05)
