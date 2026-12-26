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
             sc=np.ones((2 * n, 133)), H=1080,
             k2=np.tile(np.array([[50.0, 200.0], [600.0, 150.0]])[:, None], (n, 133, 1)))  # cadera de cada uno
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


def test_assign_identities_with_a_side_that_looks_different():
    """Cámara en un extremo: de cerca y de lejos la misma ropa da histogramas muy distintos."""
    rng = np.random.default_rng(2)
    H = {k: (lambda h: h / h.sum(1, keepdims=True))(rng.random((2, 48)) ** 6).ravel() for k in ("A_izq", "A_der", "B_izq", "B_der")}
    apps, games, truth = {}, {}, []
    for p in range(40):
        g = p // 10
        a_left = g % 2 == 0
        truth.append(int(not a_left))
        apps[p] = {"izq": H["A_izq" if a_left else "B_izq"], "der": H["B_der" if a_left else "A_der"]}
        games[p] = g
    apps[25]["izq"] = None  # sin apariencia: como sus vecinos
    swap, _ = P3.assign_identities(apps, games)
    assert [swap[p] for p in range(40)] == truth


def test_assign_identities_without_side_change():
    rng = np.random.default_rng(3)
    A, B = rng.random(96), rng.random(96)

    def seen(h):
        x = np.abs(h + rng.normal(0, 0.05, 96)).reshape(2, 48)
        return (x / x.sum(1, keepdims=True)).ravel()
    apps = {p: {"izq": seen(A), "der": seen(B)} for p in range(12)}
    assert set(P3.assign_identities(apps)[0].values()) == {0}


def test_seated_spots_finds_the_umpire_not_the_players():
    rng = np.random.default_rng(4)
    pts = []
    for _ in range(12):
        t = np.repeat(np.arange(100), 2)
        umpire = np.array([1.4, 0.6]) + rng.normal(0, 0.003, (100, 2))
        player = np.array([0.6, 0.6]) + np.cumsum(rng.normal(0, 0.02, (100, 2)), 0) + rng.normal(0, 0.1, 2)
        pts.append((100, t, np.stack([umpire, player], 1).reshape(-1, 2)))
    spots = P3.seated_spots(pts)
    assert len(spots) and np.linalg.norm(spots - [1.4, 0.6], axis=1).max() < 0.05


def test_frames_to_look_covers_hits_and_samples_the_rest():
    S = dict(n=300, event_list=[dict(f=100, label="Golpe A"), dict(f=200, label="Bote")])
    look = P3.frames_to_look(S)
    assert look[100 - P3.NEAR[0]:100 + P3.NEAR[1] + 1].all() and look[0] and look[-1]
    assert np.diff(np.flatnonzero(look)).max() <= P3.FAR_STEP and look[150:299].mean() < 0.25


def test_boxes_between_two_detections():
    a = np.array([[0, 0, 10, 20], [100, 0, 110, 20]], float)
    b = np.array([[104, 0, 114, 20], [3, 0, 13, 20], [300, 0, 310, 20]], float)
    first, last = P3.between(a, b, 1 / 3), P3.between(a, b, 2 / 3)
    assert np.allclose(sorted(first[:, 0]), [1, 100 + 4 / 3]) and np.allclose(sorted(last[:, 0]), [2, 100 + 8 / 3, 300])
    assert P3.between(np.zeros((0, 5)), b, 0.2).shape == (0, 4)


def test_watch_yields_every_wanted_frame_once_and_in_order():
    class Cap:
        i = -1

        def grab(self):
            self.i += 1
            return self.i < 40

        def read(self):
            return self.grab(), self.i
    calls = []

    def det(im):
        calls.append(im)
        return np.array([[im, 0, im + 50, 100]], float)
    look = np.zeros(40, bool)
    look[::6], look[10:23], look[-1] = True, True, True
    out = list(P3._watch(Cap(), look, det))
    assert [t for t, _, _ in out] == np.flatnonzero(look).tolist() and all(t == im for t, im, _ in out)
    assert all(abs(b[0][0] - t) < 1e-9 for t, _, b in out) and len(calls) < look.sum()


def test_select_side_skips_the_frames_nobody_looked_at():
    n = 60
    look = np.zeros(n, bool)
    look[::6], look[20:40] = True, True
    t = np.flatnonzero(look)
    k2 = np.zeros((len(t), 133, 2), np.float32)
    k2[:, :, 0] = 500 + 8 * t[:, None]
    box = np.stack([k2[:, 0, 0] - 50, np.full(len(t), 100), k2[:, 0, 0] + 50, np.full(len(t), 500)], 1)
    D = dict(n=n, H=1080, look=look, t=t, k2=k2, sc=np.ones((len(t), 133)), box=box,
             floor=np.stack([0.05 * t - 1.5, np.full(len(t), 2.0)], 1))
    idx = P3.select_side(D, 1.0)
    assert (idx[look] >= 0).all() and (idx[~look] == -1).all()
