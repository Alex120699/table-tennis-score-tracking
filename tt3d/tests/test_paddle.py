"""Pala (``tt3d.pose.paddle``): normal medida en el golpe, derecha/revés e interpolación."""
import numpy as np

from tt3d.pose import paddle as PD


def _body(z=2.4, facing=-1.0):
    """Jugador diestro de pie detrás del extremo z, mirando a la red (−z si facing = −1)."""
    q = np.zeros((33, 3))
    right = np.array([-facing, 0, 0])  # su derecha (mirando hacia −z, +x)
    q[11], q[12] = [0, 1.4, z] - 0.2 * right, [0, 1.4, z] + 0.2 * right
    q[23], q[24] = [0, 0.95, z] - 0.12 * right, [0, 0.95, z] + 0.12 * right
    q[14] = q[12] + [0, -0.25, 0.25 * facing]
    q[16] = q[14] + [0, 0, 0.25 * facing]
    q[20], q[18] = q[16] + [0.02, 0, 0.08 * facing], q[16] + [-0.02, 0, 0.08 * facing]
    q[13], q[15], q[19], q[17] = q[14] * [-1, 1, 1], q[16] * [-1, 1, 1], q[20] * [-1, 1, 1], q[18] * [-1, 1, 1]
    return q


def _scene(ball_side_x, n=40, f_hit=20):
    """Bola que llega hacia +z y sale hacia −z en f_hit, a la derecha o izquierda del jugador."""
    ball = []
    for f in range(n):
        t = (f - f_hit) / 60
        v = np.array([0, 0, 6.0]) if f < f_hit else np.array([0, 2.0, -8.0])
        ball.append([int(1000 * x) for x in np.array([ball_side_x, 1.0, 2.0]) + v * t])
    return dict(ball=ball, event_list=[dict(f=f_hit, label="Golpe", c="b")], side_z={"izq": 1.0, "der": -1.0},
                player_side={"A": "izq"})


def test_stroke_normal_and_forehand_backhand():
    q = _body()
    frames = [q] * 40
    fh = PD.strokes(_scene(+0.4), {"A": frames}, {"A": "R"})  # mirando hacia −z (y arriba), su derecha es +x
    bh = PD.strokes(_scene(-0.4), {"A": frames}, {"A": "R"})
    assert [s["kind"] for s in fh] == ["derecha"] and [s["kind"] for s in bh] == ["revés"]
    n = np.array(fh[0]["n"])
    expect = np.array([0, 2.0, -14.0]); expect /= np.linalg.norm(expect)
    assert np.degrees(np.arccos(np.clip(n @ expect, -1, 1))) < 2


def test_paddle_keeps_measured_normal_and_does_not_flip_between_fh_and_bh():
    q = _body()
    frames = [q] * 41
    n_fh = np.array([0, 0.2, -1.0]); n_fh /= np.linalg.norm(n_fh)
    n_bh = np.array([0.3, 0.1, -1.0]); n_bh /= np.linalg.norm(n_bh)  # el revés golpea con la otra cara
    tr = PD.paddle_track(frames, "R", [(0, n_fh, "derecha"), (40, n_bh, "revés")])
    m = [np.array(x[3:6]) for x in tr]
    assert np.degrees(np.arccos(np.clip(m[0] @ n_fh, -1, 1))) < 0.5
    assert np.degrees(np.arccos(np.clip(m[40] @ -n_bh, -1, 1))) < 0.5  # cara de derecha = opuesta a la del revés
    steps = [np.degrees(np.arccos(np.clip(a @ b, -1, 1))) for a, b in zip(m, m[1:])]
    assert max(steps) < 10  # gira poco a poco, sin media vuelta
    for x in tr:  # el mango está en el plano de la cara y la hoja a 17 cm de la muñeca
        assert abs(np.dot(x[3:6], x[6:9])) < 1e-6
        assert abs(np.linalg.norm(np.array(x[:3]) - q[16]) - PD.BLADE) < 1e-6


def test_invalid_strokes_are_skipped():
    q = _body()
    S = _scene(-0.4)
    S["ball"] = [[b[0], 300, 500] for b in S["ball"]]  # bola sobre la mesa y lenta: no es un golpe al alcance
    assert PD.strokes(S, {"A": [q] * 40}, {"A": "R"}) == []


def test_reach_ball_keeps_image_and_puts_ball_on_face():
    q = _body()
    C = np.array([3.6, 1.6, 4.2])
    n = np.array([0.0, 0.2, -1.0]); n /= np.linalg.norm(n)
    b = q[16] + np.array([0.05, 0.1, -0.12]) + 0.4 * (q[16] - C) / np.linalg.norm(q[16] - C)  # 40 cm más lejos
    frames = [q.copy() for _ in range(41)]
    out = PD.reach_ball(frames, "R", [(20, b, n)], C)
    q2 = out[20]
    for j in (14, 16, 18, 20, 22):  # cada punto sigue en su rayo: la imagen no cambia
        u0, u1 = (q[j] - C) / np.linalg.norm(q[j] - C), (q2[j] - C) / np.linalg.norm(q2[j] - C)
        assert np.linalg.norm(u0 - u1) < 1e-9
    off0 = abs(abs((b - q[16]) @ n) - PD.BALL_R)
    off1 = abs(abs((b - q2[16]) @ n) - PD.BALL_R)
    assert off1 < 0.05 and off1 < off0 / 4  # la bola queda (casi) sobre el plano de la cara
    assert np.allclose(out[0], q, atol=1e-4) and np.allclose(out[40], q, atol=1e-4)  # lejos del golpe no cambia


def test_estimate_floor_recovers_depth_bias():
    from types import SimpleNamespace

    from tt3d.pose.players3d import estimate_floor
    cam = SimpleNamespace(center=np.array([3.6, 1.64, 4.2]))
    st = [dict(depth_ratio=1.065 + 0.01 * np.sin(i)) for i in range(40)]
    h, est = estimate_floor(st, cam)
    assert abs(h - (1 - 1.065) * 1.64) < 0.01 and est["n"] == 40
    assert estimate_floor(st[:5], cam)[0] == 0.0  # con pocos golpes no se corrige
