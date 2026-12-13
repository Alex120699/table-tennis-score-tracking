"""Jugadores 3D con identidad (``tt3d.pose.players3d``): geometría, selección e identidad, sin GPU."""
import numpy as np

from tt3d.geometry import Camera
from tt3d.pose import players3d as P3


def _cam():
    # cámara de esquina parecida a la del partido: alta, detrás y a un lado, mirando a la mesa
    K = np.array([[2800.0, 0, 1920], [0, 2800.0, 1080], [0, 0, 1]])
    import cv2
    C = np.array([-4.0, 2.2, 5.5])
    f = -C / np.linalg.norm(C)
    r = np.cross(f, [0, 1, 0]); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    R = np.stack([r, d, f])
    if np.linalg.det(R) < 0:
        R[0] *= -1
    rvec = cv2.Rodrigues(R)[0]
    return Camera(K, rvec, -R @ C)


def _skeleton(rng, base):
    X = base + rng.normal(0, 0.3, (133, 3))
    X[:, 1] = np.abs(X[:, 1]) + 0.5
    X[15], X[16] = base + [0.1, 0.08, 0], base + [-0.1, 0.08, 0.1]  # tobillos a su altura
    return X


def test_lift_track_recovers_metric_skeleton():
    cam, rng, s = _cam(), np.random.default_rng(0), 2.0
    n = 8
    truth = [_skeleton(rng, np.array([0.3, 0.0, 2.4]) + [0.02 * t, 0, 0]) for t in range(n)]
    k2, kz = [], []
    for X in truth:
        Xc = X @ cam.R.T + cam.tvec
        k2.append(cam.project(X) / s)
        kz.append(Xc[:, 2] - Xc[15, 2] - 0.7)  # profundidad relativa con un desplazamiento arbitrario
    D = dict(n=n, H=10000, k2=np.array(k2), kz=np.array(kz), sc=np.ones((n, 133)))
    out = P3.lift_track(D, np.arange(n), cam, s, sigma_2d=0, sigma_z=0, sigma_d=0)
    err = max(np.abs(o - X).max() for o, X in zip(out, truth))
    assert err < 0.03  # el tobillo se apoya a 0,08 m: solo errores de esa aproximación


def test_in_court_and_sides():
    sd = P3.table_sides(_cam())
    assert sd["izq"] == -sd["der"]
    s = sd["izq"]
    assert P3.in_court(0.0, 2.5 * s, s)  # detrás de su extremo
    assert P3.in_court(-1.3, 1.0 * s, s)  # al lado de la esquina
    assert not P3.in_court(0.0, 0.8 * s, s)  # bajo la mesa
    assert not P3.in_court(0.0, -2.5 * s, s)  # la otra mitad
    assert not P3.in_court(0.0, 9.0 * s, s)  # público lejos


def test_nsmooth_keeps_gaps():
    a = np.array([0, 1, 2, np.nan, np.nan, 5, 6, 7.0])
    b = P3._nsmooth(a, 1.0)
    assert np.isnan(b[3]) and np.isnan(b[4])
    assert abs(b[1] - 1) < 0.2 and abs(b[6] - 6) < 0.2


def test_select_side_ignores_spectator():
    # en cada fotograma: el jugador (detrás de su extremo) y una persona lejos, fuera de la pista
    n, side = 30, 1.0
    t, floor, box = [], [], []
    for f in range(n):
        t += [f, f]
        floor += [(0.1 * np.sin(f / 5), 2.4 * side), (0.5, 8.0 * side)]
        box += [(0, 0, 100, 400), (0, 0, 60, 300)]
    D = dict(n=n, t=np.array(t), floor=np.array(floor, float), box=np.array(box, float),
             sc=np.ones((2 * n, 133)))
    idx = P3.select_side(D, side)
    assert (idx == np.arange(0, 2 * n, 2)).all()


def test_assign_identities_follows_appearance_and_games():
    rng = np.random.default_rng(1)
    A, B = rng.random(96), rng.random(96)
    A /= A.sum() / 2; B /= B.sum() / 2  # dos histogramas (torso, pantalón) normalizados
    apps, games = {}, {}
    for p in range(30):
        g = p // 10
        left, right = (A, B) if g % 2 == 0 else (B, A)
        noise = lambda h: np.abs(h + rng.normal(0, 0.002, h.shape))
        apps[p] = {"izq": noise(left), "der": noise(right)}
        games[p] = g
    swap, margin = P3.assign_identities(apps, games)
    assert [swap[p] for p in range(30)] == [0] * 10 + [1] * 10 + [0] * 10
