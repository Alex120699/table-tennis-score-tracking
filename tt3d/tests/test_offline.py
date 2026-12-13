"""Tests que no necesitan el vídeo: calibración desde los puntos de la configuración, geometría y física
contra los resultados del prototipo."""
import json

import numpy as np
import pytest

from tt3d.ball.physics import Physics
from tt3d.calib.table import calibrate
from tt3d.config import PhysicsCfg
from tt3d.geometry import Camera
from tt3d.report.summary import ball_checks

from .conftest import PROTO_CAM, REF_SCENE

W, H = 3840, 2160


def test_calibration_matches_spec(cfg):
    cam, info = calibrate(cfg.calibration, W, H)
    assert info["mean_error_px"] < 6  # SPEC §6
    assert abs(info["mean_error_px"] - 4) < 1.5  # SPEC §3: ≈ 4 px
    assert abs(cam.focal - 2950) < 100
    assert np.allclose(cam.center, [1.95, 1.48, 4.45], atol=0.1)


def test_calibration_matches_prototype_camera(cfg):
    cam, _ = calibrate(cfg.calibration, W, H)
    proto = Camera.load(PROTO_CAM)
    grid = np.array([(x, 0.76, z) for x in (-0.76, 0, 0.76) for z in (-1.37, 0, 1.37)])
    assert np.abs(cam.project(grid) - proto.project(grid)).max() < 5


def test_bounce_anchors_reproduce_prototype(cfg):
    """Los botes del saque son rayo(px) ∩ plano y = 0,78: deben coincidir con scene_example."""
    cam = Camera.load(PROTO_CAM)
    phys = Physics(PhysicsCfg(), 60.0)
    ref = json.loads(REF_SCENE.read_text())
    sv = cfg.point.serve
    for px, b in zip([sv.bounce1_px, sv.bounce2_px], ref["bounces"][:2]):
        assert np.allclose(cam.on_plane(*px, y=phys.top), b, atol=2e-3)


def test_camera_view_matches_reference():
    from tt3d.scene.export import camera_view
    ref = json.loads(REF_SCENE.read_text())
    assert camera_view(Camera.load(PROTO_CAM), H) == ref["camera"]


def test_reference_scene_passes_regression_checks():
    ref = json.loads(REF_SCENE.read_text())
    c = ball_checks(ref)
    assert c["serve_bounce1_far_side"] and c["serve_bounce2_near_side"] and c["return_bounce_far_side"]


def test_prototype_third_ball_does_not_reach_net():
    """Documenta el defecto del prototipo: en scene_example.json la tercera bola acaba a
    ~1 m de la red y el tramo siguiente arranca forzado en Z=0; el cambio de signo de Z es un salto, no un cruce."""
    c = ball_checks(json.loads(REF_SCENE.read_text()))
    assert not c["third_ball_crosses_net"]
    assert c["third_ball_gap_to_net_m"] > 0.9
    assert [429, 1.097] in c["frame_jumps_over_0.25m"]


def test_crossing_is_interpolated_and_jumps_do_not_count():
    def scene(zs, ys):
        return dict(events=dict(third=0, net=len(zs) - 1), bounces=[[0, 0.78, -1], [0, 0.78, 1], [0, 0.78, -1]],
                    ball=[[0, int(y * 1000), int(z * 1000)] for z, y in zip(zs, ys)])
    c = ball_checks(scene([-0.3, -0.1, 0.1], [0.95, 0.93, 0.89]))
    assert c["third_ball_crosses_net"] and abs(c["third_ball_net_height_m"] - 0.91) < 1e-3
    assert not c["frame_jumps_over_0.25m"]
    c = ball_checks(scene([-1.0, -0.9, 0.1], [0.95, 0.93, 0.89]))  # salto de 1 m: no es un cruce
    assert not c["third_ball_crosses_net"] and c["frame_jumps_over_0.25m"]


def test_physics_shoot_and_bounce():
    phys = Physics(PhysicsCfg(), 60.0)
    p0, p1 = np.array([0.3, 0.9, -1.5]), np.array([-0.2, 0.78, 0.8])
    v = phys.shoot(p0, p1, 25)
    tr, _ = phys.fly(p0, v, 25)
    assert np.linalg.norm(tr[-1] - p1) < 1e-4
    # hacia atrás en el tiempo se vuelve al inicio
    vend = phys.fly(p0, v, 25)[1]
    back, _ = phys.fly(p1, vend, 25, sign=-1)
    assert np.linalg.norm(back[-1] - p0) < 2e-2  # Euler explícito: no es exactamente reversible
    # un vuelo que cae sobre la mesa rebota
    tr, bounces = phys.simulate([0, 1.0, -0.5], [0, 0, 2], 20)
    assert len(bounces) == 1 and abs(bounces[0][1] - phys.top) < 1e-9
    assert tr[:, 1].min() >= phys.top - 0.01
