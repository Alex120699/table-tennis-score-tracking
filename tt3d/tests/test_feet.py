import numpy as np

from tt3d.pose.feet import SOLE, plant_feet


def _body(n=60, fps=60.0):
    """Jugador quieto con el pie izquierdo apoyado (pero flotando 0,3 m y temblando) y el derecho dando un paso."""
    rng = np.random.default_rng(0)
    out = []
    for f in range(n):
        q = np.zeros((33, 3))
        q[23], q[24] = [-0.1, 0.9, 0], [0.1, 0.9, 0]
        q[25], q[26] = [-0.12, 0.5, 0.05], [0.12, 0.5, 0.05]
        # izquierdo: apoyado, con error de altura y temblor
        base = np.array([-0.15, 0.3, 0.0]) + rng.normal(0, 0.01, 3)
        q[27], q[29], q[31] = base + [0, 0.05, 0], base, base + [0, 0, -0.15]
        # derecho: paso de 0,5 m en 0,25 s (fotogramas 20-35), levantando el pie 0,15 m
        u = np.clip((f - 20) / 15, 0, 1)
        r = np.array([0.15 + 0.5 * u, 0.03 + 0.15 * np.sin(np.pi * u), 0.0])
        q[28], q[30], q[32] = r + [0, 0.05, 0], r, r + [0, 0, -0.15]
        out.append(q)
    return out, fps


def test_planted_foot_goes_to_floor_and_moving_foot_stays_free():
    P, fps = _body()
    Q, st = plant_feet(P, 0.0, fps)
    left = np.array([min(q[29, 1], q[31, 1]) for q in Q])
    assert np.all(np.abs(left - SOLE) < 0.02)  # el apoyo, en el suelo
    assert np.std([q[29, 0] for q in Q]) < 0.003  # y sin patinar
    right = np.array([q[30, 1] for q in Q])
    assert right[27] > 0.12  # el pie que se desplaza sigue levantándose
    assert st["L"]["stance_frac"] > 0.9
    # la rodilla conserva la pierna
    shin = [np.linalg.norm(q[27] - q[25]) for q in Q]
    assert np.ptp(shin) < 0.03


def test_hidden_foot_is_rebuilt_on_floor_within_leg_reach():
    P, fps = _body()
    for f, q in enumerate(P):  # el pie derecho "tapado": la red lo pone 0,4 m en el aire y lejísimos, temblando
        if 10 <= f < 50:
            q[[28, 30, 32]] += [0.8 + 0.1 * np.sin(f), 0.4, 0]
    hid = np.zeros((len(P), 2), bool)
    hid[10:50, 1] = True
    Q, st = plant_feet(P, 0.0, fps, hid)
    for q in Q[15:45]:
        assert abs(min(q[30, 1], q[32, 1]) - SOLE) < 0.03  # en el suelo
        assert q[28, 0] < 0.8  # al alcance de la pierna (la red lo ponía a 1,3–1,5 m)
    assert st["R"]["hidden_frac"] > 0.5


def test_ray_limbs_keeps_image_and_sets_bone_lengths():
    from tt3d.pose.feet import limb_lengths, ray_limbs

    P, _ = _body(n=10)
    C = np.array([3.0, 1.6, 4.0])
    L = limb_lengths(1.75)
    unseen = np.zeros((10, 8), bool)
    Q, _ = ray_limbs(P, unseen, C, L, floor_y=0.0)
    for q0, q in zip(P, Q):
        for j in (25, 26, 27, 28, 13, 14, 15, 16):
            u0, u = (q0[j] - C) / np.linalg.norm(q0[j] - C), (q[j] - C) / np.linalg.norm(q[j] - C)
            assert np.allclose(u0, u, atol=1e-5)  # misma línea de visión: la imagen no cambia
        assert abs(np.linalg.norm(q[25] - q[23]) - L["thigh"]) < 0.02
        assert q[25, 1] >= 0.25 - 1e-6 or abs(np.linalg.norm(q[25] - q[23]) - L["thigh"]) > 0.01  # rodilla no en el suelo


def test_visible_planted_foot_goes_where_its_ray_meets_the_floor():
    """Guardia ancha y quieta, vista desde una cámara alta: la red pone el pie de atrás 0,35 m en el aire (a lo largo
    de su rayo, así que la imagen es correcta) y el cuerpo demasiado cerca de la cámara (punto 42)."""
    from tt3d.pose.feet import _to_floor, ground_depth, limb_lengths

    C = np.array([3.6, 1.65, 4.2])
    L = limb_lengths(1.76)
    true_ank = {27: np.array([-1.0, 0.09, 2.2]), 28: np.array([0.0, 0.09, 2.4])}
    n = 40
    P = []
    for f in range(n):
        q = np.zeros((33, 3))
        q[23], q[24] = [-0.55, 0.78, 2.35], [-0.4, 0.76, 2.4]
        q[25], q[26] = [-0.75, 0.45, 2.3], [-0.2, 0.45, 2.45]
        for a_, (h, t) in ((27, (29, 31)), (28, (30, 32))):
            q[a_] = true_ank[a_]
            q[h], q[t] = true_ank[a_] + [0.05, -0.06, 0], true_ank[a_] + [-0.15, -0.06, 0]
        # el cuerpo 0,3 m demasiado cerca de la cámara, por sus rayos
        z = np.linalg.norm(q[23] - C)
        q = C + (q - C) * (1 - 0.3 / z)
        # y el pie de atrás, además, a lo largo de su rayo hasta 0,35 m de altura
        for j in (27, 29, 31):
            u = q[j] - C
            q[j] = C + u * ((0.35 - C[1]) / u[1])
        P.append(q)
    Q, gd = ground_depth(P, C, (np.zeros(3) - C) / np.linalg.norm(C), 0.0, 60.0, L)
    Q, st = plant_feet(Q, 0.0, 60.0, None, L, C)
    for q in Q[5:35]:
        for a_ in (27, 28):
            assert q[a_, 1] < 0.16  # los dos pies en el suelo
            g = _to_floor(C, P[20][a_], 0.09)
            assert np.linalg.norm(q[a_] - true_ank[a_]) < 0.25 or np.linalg.norm(q[a_] - g) < 0.25
        assert np.linalg.norm(q[23] - q[27]) < 0.97 * (L["thigh"] + L["shin"]) + 0.02  # al alcance
    assert gd["moved"] > 0.1
