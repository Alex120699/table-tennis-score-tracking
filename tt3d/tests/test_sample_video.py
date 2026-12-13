"""Regresión con el vídeo de ejemplo (SPEC §3 y §6). Se omite si no está TT3D_SAMPLE_VIDEO."""
import json

import numpy as np
import pytest

from .conftest import REF_SCENE, REF_SCENE_V2

pytestmark = pytest.mark.video


def test_calibration(sample_run):
    _, r = sample_run
    c = r["calibration"]
    assert c["mean_error_px"] < 6
    assert np.allclose(c["camera_position"], [1.95, 1.48, 4.45], atol=0.1)


def test_camera_is_static(sample_run):
    _, r = sample_run
    assert r["registration"]["p95_disp_px"] < 3


def test_pose_detection_counts(sample_run):
    _, r = sample_run
    p = r["pose"]
    assert p["frames"] == 496
    assert p["detected"]["negro"] >= 490  # prototipo: 496/496
    assert 450 <= p["detected"]["rojo"] <= 480  # prototipo: 464 (sale de cuadro al final)


def test_ball_segments(sample_run):
    _, r = sample_run
    seg = {s["name"]: s for s in r["segments"]}
    for name in ["toss", "serve", "serve/over_net", "serve/to_receiver", "return", "return/to_server", "third",
                 "after_net"]:
        assert seg[name]["median_px"] <= 14, name  # prototipo: 4–13 px por tramo


# ---- SPEC §6 -------------------------------------------------------------------------------------------
def test_serve_two_bounces_return_one(sample_run):
    _, r = sample_run
    c = r["ball_checks"]
    assert c["serve_bounce1_far_side"] and c["serve_bounce2_near_side"]  # saque: Z<0 y luego Z>0
    assert c["return_bounce_far_side"]  # resto: Z<0


def test_third_ball_crosses_net_at_tape_height(sample_run):
    """La tercera bola cruza de verdad Z = 0 (sin salto) a la altura de la cinta: toque de red."""
    _, r = sample_run
    c = r["ball_checks"]
    assert c["third_ball_crosses_net"]
    assert 0.88 <= c["third_ball_net_height_m"] <= 0.93  # cinta a 0,915 m


def test_no_jumps_between_frames(sample_run):
    _, r = sample_run
    assert r["ball_checks"]["frame_jumps_over_0.25m"] == []


def test_hits_are_continuous(sample_run):
    _, r = sample_run
    seg = {s["name"]: s for s in r["segments"]}
    assert seg["return"]["info"]["hit_gap"] < 0.15
    assert seg["third"]["info"]["hit_gap"] < 0.15


# ---- referencia -----------------------------------------------------------------------------------------
def test_scene_close_to_prototype_where_anchored(sample_run):
    """Botes y saque por encima de la red (anclados en los dos botes) coinciden con el prototipo."""
    out, _ = sample_run
    ours = json.loads((out / "scene" / "scene.json").read_text())
    ref = json.loads(REF_SCENE.read_text())
    assert np.allclose(ours["bounces"], ref["bounces"], atol=0.005)
    for k in ("serve", "bounce1", "bounce2", "bounce3"):
        assert ours["events"][k] == ref["events"][k]
    d = [np.linalg.norm(np.subtract(ours["ball"][k], ref["ball"][k])) for k in range(335, 361)]
    assert max(d) < 5  # mm


def test_scene_matches_v2_reference(sample_run):
    out, _ = sample_run
    ours = json.loads((out / "scene" / "scene.json").read_text())
    ref = json.loads(REF_SCENE_V2.read_text())
    assert ours["events"] == ref["events"]
    d = [np.linalg.norm(np.subtract(a, b)) for a, b in zip(ours["ball"], ref["ball"]) if a and b]
    assert len(d) > 170 and np.median(d) < 10  # mm
