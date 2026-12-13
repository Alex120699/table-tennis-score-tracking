"""La reconstrucción por tramos sin el vídeo: las trayectorias 2D se fabrican proyectando la bola de la
escena de referencia del paso 1 (scene_v2) y los jugadores salen de la misma escena. No es un punto fijo
exacto: con píxeles perfectos los priors (contacto del saque, palas) reparten de otra forma la profundidad
de los tramos sin anclaje (lanzamiento, golpes), pero eventos, botes, red y reproyección deben conservarse."""
import json

import numpy as np

from tt3d.ball.physics import Physics
from tt3d.ball.reconstruct import reconstruct
from tt3d.geometry import Camera
from tt3d.config import PhysicsCfg
from tt3d.pose.placement import bat
from tt3d.report.summary import ball_checks
from tt3d.scene.export import build_scene

from .conftest import PROTO_CAM, REF_SCENE_V2

TRACKS = [(302, 313), (334, 367), (384, 418), (419, 428), (429, 442)]  # (inicio, fin) de las trayectorias


def _run(cfg):
    ref = json.loads(REF_SCENE_V2.read_text())
    cam = Camera.load(PROTO_CAM)
    players = {k: [None if q is None else np.array(q, float).reshape(33, 3) / 1000 for q in v]
               for k, v in ref["players"].items()}
    tracks = []
    for a, b in TRACKS:
        fr = [k for k in range(a, b + 1) if ref["ball"][k]]
        pts = cam.project(np.array([ref["ball"][k] for k in fr]) / 1000)
        tracks.append({k: p.tolist() for k, p in zip(fr, pts)})
    phys = Physics(PhysicsCfg(), ref["fps"])
    res = reconstruct(cam, phys, tracks, players, lambda n, k: bat(players, n, k, 0.17), cfg.point, ref["n"])
    return ref, res, build_scene(ref["fps"], ref["n"], players, res.ball, res.events, res.bounces)


def test_reconstruct_is_fixed_point_of_reference(cfg):
    ref, res, scene = _run(cfg)
    assert res.events == ref["events"]
    assert np.allclose(scene["bounces"], ref["bounces"], atol=0.01)
    seg = {s.name: s for s in res.segments}
    assert set(seg) == {"serve", "serve/over_net", "serve/to_receiver", "return", "return/to_server", "third",
                        "after_net", "toss"}
    d = np.array([np.linalg.norm(np.subtract(a, b)) for a, b in zip(scene["ball"], ref["ball"]) if a and b])
    assert len(d) > 170
    assert np.median(d) < 60  # mm (el error va a lo largo del rayo de cámara, sobre todo en el lanzamiento)
    over_net = [np.linalg.norm(np.subtract(scene["ball"][k], ref["ball"][k])) for k in range(335, 361)]
    assert max(over_net) < 15  # saque anclado en los dos botes
    for name in ("serve/over_net", "return", "return/to_server", "third"):
        assert seg[name].median_px < 2, name
    for s in res.segments:
        assert s.median_px < 10, s.name
    c = ball_checks(scene)
    assert c["serve_bounce1_far_side"] and c["serve_bounce2_near_side"] and c["return_bounce_far_side"]
    assert c["third_ball_crosses_net"] and c["frame_jumps_over_0.25m"] == []
    assert abs(c["third_ball_net_height_m"] - ball_checks(ref)["third_ball_net_height_m"]) < 0.01
