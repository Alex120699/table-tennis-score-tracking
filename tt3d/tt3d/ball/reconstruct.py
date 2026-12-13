"""Reconstrucción 3D de la bola por tramos anclados (SPEC §5.4), con continuidad en los golpes y la red.

Derivada de ``fit_ball4.py`` del prototipo, con dos cambios:

- **Toque de red anclado**: igual que un bote se ancla en el plano de la mesa, el toque de red se ancla en el
  plano Z = 0 (rayo del píxel de la bola ∩ plano de la red). El fotograma del toque se elige entre la última
  observación antes de la red y la primera después, minimizando el error de los tramos que lo tocan más un prior
  suave de altura cerca de la cinta. En el prototipo la tercera bola acababa a ~0,9 m de la red.
- **Continuidad en los golpes**: el punto de golpe es el mismo para el tramo que llega y el que sale, y ambos se
  ajustan a la vez (toss↔saque, llegada↔resto, resto↔tercera bola, tercera bola↔red↔después). En el prototipo
  cada tramo se ajustaba por separado y la bola saltaba 0,4–1 m en cada golpe.

Los fotogramas de eventos, las trayectorias elegidas y las observaciones añadidas a mano siguen viniendo de
``PointCfg``; para partidos completos, con eventos automáticos, ver ``ball/rally.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..config import PointCfg
from ..geometry import Camera
from .physics import Physics

PX_SIGMA = 4.0  # px: peso de las observaciones frente a los priors


@dataclass
class Segment:
    name: str
    f0: int
    f1: int
    n_obs: int
    median_px: float
    max_px: float
    info: dict = field(default_factory=dict)


@dataclass
class BallResult:
    ball: list  # por fotograma: None | array (3,) en metros
    events: dict[str, int]
    bounces: list[np.ndarray]
    segments: list[Segment]
    obs: list[dict[int, np.ndarray]]  # observaciones usadas (para la imagen de depuración)


def _track(T: dict[int, dict], ref) -> dict[int, np.ndarray]:
    if ref.start in T:
        return T[ref.start]
    near = [s for s in T if abs(s - ref.start) <= ref.tolerance]
    if not near:
        raise KeyError(f"no hay trayectoria que empiece en el fotograma {ref.start} (±{ref.tolerance}); "
                       f"inicios disponibles: {sorted(T)}")
    return T[min(near, key=lambda s: abs(s - ref.start))]


def _obs(d: dict) -> dict[int, np.ndarray]:
    return {int(k): np.array(v, float) for k, v in d.items()}


def _robust(r, c: float = 0.75):
    """Pérdida soft_l1 aplicada solo a los residuos de píxel (ya divididos por PX_SIGMA), para poder combinarlos
    con priors cuadráticos en un mismo ``least_squares`` lineal: devuelve r' con r'² = ρ(r²).
    c = 0,75 ≈ 3 px, como el ``f_scale=3`` del prototipo."""
    r = np.asarray(r, float)
    return c * np.sqrt(2 * (np.sqrt(1 + (r / c) ** 2) - 1))


def _best(fun, starts, **kw):
    """least_squares desde varios puntos de partida; devuelve el de menor coste."""
    best = None
    for x0 in starts:
        r = least_squares(fun, x0, **kw)
        if best is None or r.cost < best.cost:
            best = r
    return best


def reconstruct(cam: Camera, phys: Physics, tracks: list[dict], players: dict, bat_fn, pc: PointCfg,
                N: int, min_track_len: int = 6) -> BallResult:
    fly, shoot = phys.fly, phys.shoot
    on_table = lambda u, v: cam.on_plane(u, v, phys.top)  # noqa: E731
    T = {min(map(int, t)): {int(k): np.array(v, float) for k, v in t.items()} for t in tracks if len(t) >= min_track_len}
    ev = pc.events

    sel_cache: dict = {}

    def err(tr, f0, obs):
        """Error (px) de las observaciones cuyos fotogramas cubre el tramo tr (que empieza en f0)."""
        key = (id(obs), f0, len(tr))
        if key not in sel_cache:
            fs = [f for f in sorted(obs) if 0 <= f - f0 < len(tr)]
            sel_cache[key] = (np.array(fs, int) - f0, np.array([obs[f] for f in fs], float).reshape(-1, 2), obs)
        idx, o, _ = sel_cache[key]
        if not len(idx):
            return np.zeros(0)
        d = cam.project(tr[idx]) - o
        return np.sqrt((d * d).sum(1))

    ball: list = [None] * N
    segments: list[Segment] = []

    def put(f0, tr):
        for i, p in enumerate(tr):
            if 0 <= f0 + i < N:
                ball[f0 + i] = p

    def rep(name, f0, tr, obs, **info):
        e = err(tr, f0, obs)
        e = e if len(e) else np.array([np.nan])
        segments.append(Segment(name, f0, f0 + len(tr) - 1, len(obs), float(np.median(e)), float(np.max(e)), info))

    # ------------------------------------------------------------------ toss + saque (contacto compartido)
    sv = pc.serve
    SA = _obs(sv.obs)
    obsT = _track(T, pc.toss.track)
    fT0, fA0, fB1, fB2, fR = ev.toss, ev.serve, ev.bounce1, ev.bounce2, ev.ret
    B1 = on_table(*sv.bounce1_px)
    prior = np.array(sv.contact_prior)

    def toss_traj(pA, vin):
        """Hacia atrás desde el contacto con la velocidad de llegada vin: fotogramas fT0..fA0."""
        back, _ = fly(pA, vin, fA0 - fT0, sign=-1)
        return back[::-1]

    def res_ts(x):
        pA, vin = x[:3], x[3:]
        tr, _ = fly(pA, shoot(pA, B1, fB1 - fA0), fB1 - fA0)
        return np.r_[err(tr, fA0, SA) / PX_SIGMA, err(toss_traj(pA, vin), fT0, obsT) / PX_SIGMA,
                     (pA - prior) / sv.contact_sigma]

    x = _best(res_ts, [np.r_[prior, 0.0, vy, 0.0] for vy in (-2.0, -4.0, -6.0)]).x
    pA, vin = x[:3], x[3:]
    vA = shoot(pA, B1, fB1 - fA0)
    trA, _ = fly(pA, vA, fB1 - fA0)
    trT = toss_traj(pA, vin)

    B2 = on_table(*sv.bounce2_px)
    obsB = {k: v for k, v in _track(T, sv.over_net_track).items() if k >= sv.over_net_from}
    trB, _ = fly(B1, shoot(B1, B2, fB2 - fB1), fB2 - fB1)
    net_h = float(trB[np.argmin(np.abs(trB[:, 2]))][1])

    # ------------------------------------------------------------------ llegada al resto + resto (golpe compartido)
    # El golpe (fotograma y punto) se comparte entre el tramo que llega y el que sale. El fotograma manual se
    # toma como aproximado: se prueba ± hit_frame_search y se queda el de menor coste.
    obsC = _obs(sv.to_receiver_obs)
    obsR = _track(T, pc.ret.track)
    fRB = ev.bounce3
    RB = on_table(*obsR[fRB])
    OR1 = {k: v for k, v in obsR.items() if k < fRB}
    hs, W = pc.hit_sigma, pc.hit_frame_search

    def solve_ret(fR):
        RBAT = bat_fn(pc.receiver, fR)

        def chain(x):
            trC, _ = fly(B2, x[:3], fR - fB2)  # fotogramas fB2..fR; trC[-1] = llegada al golpe
            pR = x[3:]  # salida del resto (= llegada, salvo lo que permita hit_sigma)
            trR1, _ = fly(pR, shoot(pR, RB, fRB - fR), fRB - fR)
            return trC, trR1

        def res(x):
            trC, trR1 = chain(x)
            return np.concatenate([_robust(np.concatenate([err(trC, fB2, obsC), err(trR1, fR, OR1)]) / PX_SIGMA),
                         (trC[-1] - RBAT) / sv.receiver_bat_sigma, (x[3:] - trC[-1]) / hs])

        v0 = shoot(B2, RBAT, fR - fB2)
        r = least_squares(res, np.r_[v0, fly(B2, v0, fR - fB2)[0][-1]])
        return dict(f=fR, cost=float(r.cost), x=r.x, chain=chain, bat=RBAT)

    ret_c = [solve_ret(f) for f in range(ev.ret - W, ev.ret + W + 1)]
    rb = min(ret_c, key=lambda c: c["cost"])
    fR, RBAT = rb["f"], rb["bat"]
    trC, trR1 = rb["chain"](rb["x"])
    pR = rb["x"][3:]

    # ------------------------------------------------------------------ resto → tercera bola → red → después
    obs3 = {k: v for k, v in _track(T, pc.third.track).items() if k <= pc.third.last_frame and v[0] > pc.third.min_x_px}
    obs3.update(_obs(pc.third.extra_obs))
    obsN = _obs(pc.after_net.obs)
    # observaciones entre el bote del resto y la red: cada una la explica el tramo que cubre su fotograma, así el
    # coste es comparable para cualquier fotograma de golpe
    O23 = {**{k: v for k, v in obsR.items() if k > fRB}, **obs3}
    fa, fb = max(obs3), min(obsN)
    nc = pc.net

    def net_anchor(fN):
        """Rayo del píxel de la bola en fN (interpolado entre fa y fb) ∩ plano de la red Z = 0."""
        px = obs3[fa] + (obsN[fb] - obs3[fa]) * (fN - fa) / (fb - fa)
        d = cam.ray(*px)
        return cam.center + (0.0 - cam.center[2]) / d[2] * d

    def solve_after(fN):
        P = net_anchor(fN)
        fl = max(obsN) - fN
        vg = np.array(pc.after_net.v_guess)
        r = _best(lambda v: _robust(err(fly(P, v, fl)[0], fN, obsN) / PX_SIGMA),
                  [vg * s for s in np.linspace(0.6, 1.6, 6)])
        return P, r

    after = {fN: solve_after(fN) for fN in range(fa + 1, fb + 1)}

    def solve_third(f3, fN):
        P, an = after[fN]
        NBAT = bat_fn(pc.server, f3)

        def chain(x):
            trR2, _ = fly(RB, x[:3], f3 - fRB)  # fotogramas fRB..f3; trR2[-1] = llegada al golpe
            p3 = x[3:]  # salida de la tercera bola
            v3 = shoot(p3, P, fN - f3)
            tr3, _ = fly(p3, v3, fN - f3)
            return trR2, tr3, v3

        def res(x):
            trR2, tr3, _ = chain(x)
            return np.concatenate([_robust(np.concatenate([err(trR2, fRB, O23), err(tr3, f3, O23)]) / PX_SIGMA),
                         (trR2[-1] - NBAT) / pc.ret.bat_sigma, (x[3:] - trR2[-1]) / hs])

        v0 = shoot(RB, NBAT, f3 - fRB)
        r = least_squares(res, np.r_[v0, fly(RB, v0, f3 - fRB)[0][-1]])
        cost = 2 * (r.cost + an.cost) + ((P[1] - nc.tape_height) / nc.height_sigma) ** 2
        return dict(f3=f3, fN=fN, P=P, cost=float(cost), x=r.x, vN=an.x, chain=chain, bat=NBAT)

    # búsqueda por coordenadas (red ↔ golpe) en vez de la rejilla completa: mismo óptimo, la mitad de ajustes
    memo: dict = {}

    def get(f3, fN):
        if (f3, fN) not in memo:
            memo[(f3, fN)] = solve_third(f3, fN)
        return memo[(f3, fN)]

    best = get(ev.third, min(after, key=lambda fN: get(ev.third, fN)["cost"]))
    for _ in range(3):
        b3 = min((get(f, best["fN"]) for f in range(ev.third - W, ev.third + W + 1)), key=lambda c: c["cost"])
        bN = min((get(b3["f3"], f) for f in after), key=lambda c: c["cost"])
        if (bN["f3"], bN["fN"]) == (best["f3"], best["fN"]):
            break
        best = bN
    cands = list(memo.values())
    f3, fN, P, NBAT = best["f3"], best["fN"], best["P"], best["bat"]
    trR2, tr3, v3 = best["chain"](best["x"])
    trN, _ = fly(P, best["vN"], ev.end - fN)
    fl = np.where(trN[:, 1] < pc.after_net.floor_y)[0]
    trN = trN[:fl[0] + 1] if len(fl) else trN
    OR2 = {k: v for k, v in O23.items() if k <= f3}
    obs3 = {k: v for k, v in O23.items() if k >= f3}

    # ------------------------------------------------------------------ escena y métricas
    put(fT0, trT)
    put(fA0, trA)
    put(fB1, trB)
    put(fB2, trC)
    put(fR, trR1)
    put(fRB, trR2)
    put(f3, tr3)
    put(fN, trN)

    rep("toss", fT0, trT, obsT, apex=float(trT[:, 1].max()))
    rep("serve", fA0, trA, SA, contact=pA.round(3).tolist(), speed=float(np.linalg.norm(vA)))
    rep("serve/over_net", fB1, trB, obsB, net_height=net_h)
    rep("serve/to_receiver", fB2, trC, obsC, bounces=[B1.round(3).tolist(), B2.round(3).tolist()])
    rep("return", fR, trR1, OR1, contact=pR.round(3).tolist(), hit_gap=float(np.linalg.norm(pR - trC[-1])),
        bounce=RB.round(3).tolist(), receiver_bat=RBAT.round(3).tolist(),
        candidates={c["f"]: round(c["cost"], 1) for c in ret_c})
    rep("return/to_server", fRB, trR2, OR2, server_bat=NBAT.round(3).tolist())
    rep("third", f3, tr3, obs3, speed=float(np.linalg.norm(v3)), hit_gap=float(np.linalg.norm(tr3[0] - trR2[-1])),
        net_frame=fN, net_height=float(P[1]),
        net_x=float(P[0]), candidates={f"{c['f3']}/{c['fN']}": round(c["cost"], 1) for c in cands})
    on_tbl = any(abs(p[0]) < 0.7625 and abs(p[2]) < 1.37 and p[1] < 0.8 for p in trN)
    rep("after_net", fN, trN, obsN, speed=float(np.linalg.norm(best["vN"])), lands_on_table=bool(on_tbl),
        last=trN[-1].round(3).tolist())

    events = dict(serve=fA0, bounce1=fB1, bounce2=fB2, ret=fR, bounce3=fRB, third=f3, net=fN)
    return BallResult(ball, events, [B1, B2, RB], segments, [SA, obsB, obsC, obsR, obs3, obsN, obsT])
