"""Reconstrucción 3D genérica de un peloteo: una lista de eventos y vuelos anclados entre ellos.

Sirve para peloteos de cualquier longitud en partidos completos.

Modelo: cada evento tiene un punto 3D. Un **bote** está en el plano de la mesa (2 incógnitas: x, z), un toque de
**red** en el plano Z = 0 (x, y) y un **golpe** es libre (x, y, z) con un prior suave de altura. Entre dos eventos
la bola vuela libre (gravedad + arrastre) y la velocidad inicial sale por *shooting* para llegar al siguiente
anclaje en el número de fotogramas que los separa, así que la trayectoria es continua por construcción. Antes del
primer evento y después del último, la bola vuela con una velocidad libre (3 incógnitas cada una). Todo se ajusta
a la vez minimizando el error de reproyección (pérdida robusta) de las observaciones 2D.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import math

import numpy as np
from scipy.optimize import least_squares

from ..config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L
from ..geometry import Camera
from .physics import Physics

PX = 4.0  # px: escala de los residuos de imagen
BOUNCE_SIG = (1.5, 0.8)  # m/s: tolerancia (horizontal, vertical) de la ley del bote; None = sin ella
SUBFRAME: float | None = 0.45  # fotogramas: cuánto puede caer un evento antes o después de su fotograma (None = en él)
TAU_SIG = 1.0  # prior (suave) de ese desfase, para que quede en 0 cuando las observaciones no lo fijan
SPIN: float | None = 4.0  # m/s²: escala del prior de la aceleración por efecto (Magnus) de cada vuelo;
# None = sin efecto. Valor por defecto de ``fit_rally`` (se lee en cada llamada)


@dataclass
class Event:
    f: int
    kind: str  # "hit" | "bounce" | "net"


@dataclass
class RallyResult:
    ball: dict  # {f: [x, y, z]}
    events: list[dict]
    px_err: dict  # {f: error en px}
    segments: list[dict] = field(default_factory=list)
    cost: float = 0.0


def _ray_plane(cam: Camera, uv, axis: int, value: float) -> np.ndarray:
    d = cam.ray(*uv)
    return cam.center + (value - cam.center[axis]) / d[axis] * d


def _init_events(cam, phys, obs, events):
    """Valores iniciales: botes y red en su plano bajo la observación más cercana; golpes detrás de la mesa en
    el lado del bote anterior (o del siguiente, si es el primer golpe: el saque bota en el propio campo)."""
    fs = np.array(sorted(obs))

    def near(f):
        return obs[int(fs[np.argmin(np.abs(fs - f))])]

    pts = []
    for e in events:
        if e.kind == "bounce":
            pts.append(_ray_plane(cam, near(e.f), 1, phys.top))
        elif e.kind == "net":
            pts.append(_ray_plane(cam, near(e.f), 2, 0.0))
        else:
            pts.append(None)
    for i, e in enumerate(events):
        if e.kind != "hit":
            continue
        prev = [p for p, q in zip(pts[:i], events[:i]) if q.kind == "bounce"]
        nxt = [p for p, q in zip(pts[i + 1:], events[i + 1:]) if q.kind == "bounce"]
        side = np.sign(prev[-1][2]) if prev else (np.sign(nxt[0][2]) if nxt else 1.0)
        pts[i] = _ray_plane(cam, near(e.f), 2, side * (TABLE_HALF_L + 0.3))
    return pts


def _sparsity(events, fo, f_first, f_last, n_spin, n_res, bidx=(), n_tau=0):
    """Qué incógnitas afectan a cada residuo: una observación solo depende de los dos eventos que la rodean (y
    del efecto de ese vuelo). Con esto el jacobiano por diferencias agrupa columnas y cuesta unas pocas
    evaluaciones en lugar de una por incógnita."""
    from scipy.sparse import lil_matrix
    cols, k = [], 0
    for e in events:
        n = 3 if e.kind == "hit" else 2
        cols.append(list(range(k, k + n)))
        k += n
    vin, vout = list(range(k, k + 3)), list(range(k + 3, k + 6))
    spin0 = k + 6
    n_par = k + 6 + n_spin + n_tau
    if n_tau:  # el desfase de un evento afecta a lo mismo que su posición
        for i in range(len(events)):
            cols[i].append(k + 6 + n_spin + i)
    A = lil_matrix((n_res, n_par), dtype=int)
    fe = [e.f for e in events]
    for r, f in enumerate(fo):
        j = int(np.searchsorted(fe, f, side="right")) - 1  # último evento con fe <= f
        cs = []
        for i in (j - 2, j - 1, j, j + 1, j + 2) if n_tau else (j - 1, j, j + 1):  # conservador cerca de los eventos
            if 0 <= i < len(events):
                cs += cols[i]
        if j < 0 or (j == 0 and f == fe[0]) or (n_tau and j <= 1 and f - fe[0] <= 2):
            cs += vin
        if j >= len(events) - 1 or (n_tau and fe[-1] - f <= 2):
            cs += vout
        if n_spin:
            for sgi in (j - 2, j - 1, j, j + 1) if n_tau else (j - 1, j):
                if 0 <= sgi < len(events) - 1:
                    cs += list(range(spin0 + 3 * sgi, spin0 + 3 * sgi + 3))
        for c in cs:
            A[2 * r, c] = A[2 * r + 1, c] = 1
    r = 2 * len(fo)
    for i, e in enumerate(events):
        if e.kind == "hit":
            A[r, cols[i][1]] = 1
            r += 1
    for c in range(n_spin):
        A[r + c, spin0 + c] = 1
    r += n_spin
    for c in range(n_tau):
        A[n_res - n_tau + c, k + 6 + n_spin + c] = 1
    for i in bidx:  # velocidades al llegar y salir del bote: eventos vecinos y efecto de los dos vuelos
        cs = [c for j in (i - 1, i, i + 1) if 0 <= j < len(events) for c in cols[j]]
        cs += vin if i == 0 else []
        cs += vout if i == len(events) - 1 else []
        if n_spin:
            cs += [spin0 + 3 * sg + q for sg in (i - 1, i) if 0 <= sg < len(events) - 1 for q in range(3)]
        for q in range(3):
            for col in cs:
                A[r, col] = 1
            r += 1
    return A


def fit_rally(cam: Camera, phys: Physics, obs: dict, events: list[Event], hit_y=(1.0, 0.5),
              spin=..., init: dict | None = None, bounce_sig=..., subframe=...) -> RallyResult:
    """``obs``: {f: (u, v)} en píxeles del vídeo original; ``events`` ordenados por fotograma. ``spin``: escala
    (m/s²) del prior de la aceleración de efecto de cada vuelo entre eventos (None = sin efecto). ``init``:
    {(f, kind): [x, y, z]} posiciones de partida (de un ajuste anterior) para arrancar en caliente."""
    if bounce_sig is ...:
        bounce_sig = BOUNCE_SIG
    if spin is ...:
        spin = SPIN
    if subframe is ...:
        subframe = SUBFRAME
    obs = {int(f): np.asarray(v, float) for f, v in obs.items()}
    events = sorted(events, key=lambda e: e.f)
    f_first, f_last = min(obs), max(obs)
    P0 = _init_events(cam, phys, obs, events)
    if init:
        P0 = [np.asarray(init.get((e.f, e.kind), p), float) for e, p in zip(events, P0)]
    n_spin = 3 * (len(events) - 1) if spin else 0
    n_tau = len(events) if subframe else 0

    # vector de incógnitas
    def pack(pts, vin, vout):
        x = []
        for p, e in zip(pts, events):
            x += [p[0], p[2]] if e.kind == "bounce" else [p[0], p[1]] if e.kind == "net" else list(p)
        return np.r_[x, vin, vout, np.zeros(n_spin), np.zeros(n_tau)]

    def unpack(x):
        pts, k = [], 0
        for e in events:
            if e.kind == "bounce":
                pts.append(np.array([x[k], phys.top, x[k + 1]]))
                k += 2
            elif e.kind == "net":
                pts.append(np.array([x[k], x[k + 1], 0.0]))
                k += 2
            else:
                pts.append(np.array(x[k:k + 3]))
                k += 3
        return pts, x[k:k + 3], x[k + 3:k + 6], x[k + 6:k + 6 + n_spin].reshape(-1, 3), x[k + 6 + n_spin:]

    def trajectory(x):
        pts, vin, vout, ex, tau = unpack(x)
        if not n_tau:
            tau = np.zeros(len(events))
        traj = {}
        vel_in, vel_out = [None] * len(events), [None] * len(events)  # velocidad al llegar / salir de cada evento
        vel_in[0], vel_out[-1] = vin, vout
        # El evento i ocurre en te[i] = events[i].f + tau[i]. Un fotograma pertenece al vuelo en cuyo intervalo
        # [te[j], te[j+1]) cae (en tau = 0 el fotograma del evento da la posición del evento).
        te = [e.f + t for e, t in zip(events, tau)]
        last = math.ceil(te[0]) - 1  # hacia atrás desde el primer evento
        if f_first <= last:
            back, _, _ = phys.flight(pts[0], vin, te[0] - last, last - f_first, 0.0, sign=-1)
            for i, p in enumerate(back):
                traj[last - i] = p
        for j, ((a, pa), (b, pb)) in enumerate(zip(zip(events, pts), zip(events[1:], pts[1:]))):
            f1, f2 = math.ceil(te[j]), math.ceil(te[j + 1]) - 1
            e = ex[j] if n_spin else None
            if te[j + 1] - te[j] < 0.05:
                raise ValueError("eventos cruzados")
            if f2 >= f1:
                lead, n, tail = f1 - te[j], f2 - f1, te[j + 1] - f2
            else:  # ningún fotograma dentro del vuelo
                lead, n, tail = te[j + 1] - te[j], -1, 0.0
            v0 = phys.shoot_t(pa, pb, lead, n, tail, e)
            tr, _, v1 = phys.flight(pa, v0, lead, n, tail, extra=e)
            vel_out[j], vel_in[j + 1] = v0, v1
            for i, p in enumerate(tr):
                traj[f1 + i] = p
        first = math.ceil(te[-1])
        if f_last >= first:
            fw, _, _ = phys.flight(pts[-1], vout, first - te[-1], f_last - first, 0.0)
            for i, p in enumerate(fw):
                traj[first + i] = p
        return traj, pts, ex, (vel_in, vel_out), tau

    fo = sorted(obs)
    O = np.array([obs[f] for f in fo])

    bidx = [i for i, e in enumerate(events) if e.kind == "bounce"] if bounce_sig else []
    n_res = 2 * len(fo) + sum(e.kind == "hit" for e in events) + n_spin + 3 * len(bidx) + n_tau
    c = phys.cfg

    def bounce_res(vel):
        """Un bote solo invierte la velocidad vertical (restitución) y frena algo la horizontal (rozamiento); el
        efecto lo cambia, de ahí la tolerancia. Es lo que distingue un bote de un golpe, que cambia todo."""
        out = []
        for i in bidx:
            vi, vo = vel[0][i], vel[1][i]
            out += [(vo[0] - c.friction * vi[0]) / bounce_sig[0], (vo[1] + c.restitution * vi[1]) / bounce_sig[1],
                    (vo[2] - c.friction * vi[2]) / bounce_sig[0]]
        return out

    def residuals(x):
        try:
            traj, pts, ex, vel, tau = trajectory(x)
            P = np.array([traj[f] for f in fo])
            r = (cam.project(P) - O).ravel() / PX
        except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
            return np.full(n_res, 1e3)
        if not np.all(np.isfinite(r)):  # el shooting no converge (vuelo imposible): residuo grande
            return np.full(n_res, 1e3)
        pri = [(p[1] - hit_y[0]) / hit_y[1] for p, e in zip(pts, events) if e.kind == "hit"]
        out = np.r_[r, pri, ex.ravel() / spin if n_spin else [], bounce_res(vel), tau / TAU_SIG if n_tau else []]
        return out if np.all(np.isfinite(out)) else np.full(n_res, 1e3)

    # límites: cada bote se queda en su campo (el de su valor inicial) y dentro de la mesa con margen
    v0 = np.zeros(3)
    x0 = pack(P0, v0, v0)
    lo, hi = np.full(len(x0), -np.inf), np.full(len(x0), np.inf)
    k = 0
    for p, e in zip(P0, events):
        if e.kind == "bounce":
            lo[k], hi[k] = -0.9, 0.9
            lo[k + 1], hi[k + 1] = (0.0, 1.5) if p[2] >= 0 else (-1.5, 0.0)
            x0[k + 1] = np.clip(x0[k + 1], lo[k + 1] + 1e-3, hi[k + 1] - 1e-3)
            x0[k] = np.clip(x0[k], -0.89, 0.89)
        elif e.kind == "net":  # en la red: entre los postes y entre la mesa y la cinta (+ radio de la bola)
            lo[k], hi[k] = -NET_POST_X, NET_POST_X
            lo[k + 1], hi[k + 1] = phys.top - 0.02, NET_TOP_Y + 0.025
            x0[k] = np.clip(x0[k], lo[k] + 1e-3, hi[k] - 1e-3)
            x0[k + 1] = np.clip(x0[k + 1], lo[k + 1] + 1e-3, hi[k + 1] - 1e-3)
        k += 2 if e.kind in ("bounce", "net") else 3
    if n_tau:
        fe = [e.f for e in events]  # sin cruzarse con el evento vecino
        d = np.diff(fe)
        gap = np.minimum(np.r_[99, d], np.r_[d, 99])
        lim = np.minimum(subframe, 0.45 * np.array(gap))
        lo[-n_tau:], hi[-n_tau:] = -lim, lim
    from scipy.optimize._numdiff import approx_derivative, group_columns
    A = _sparsity(events, fo, f_first, f_last, n_spin, n_res, bidx, n_tau).tocsc()
    groups = group_columns(A)

    def jac(x):  # diferencias agrupadas (pocas evaluaciones), devuelto denso para el resolvedor exacto
        return approx_derivative(residuals, x, method="2-point", sparsity=(A, groups),
                                 bounds=(lo, hi)).toarray()

    sol = least_squares(residuals, x0, jac=jac, loss="soft_l1", f_scale=1.0, x_scale="jac", max_nfev=400,
                        bounds=(lo, hi), tr_solver="exact")
    try:
        traj, pts, ex, _, tau = trajectory(sol.x)
    except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
        traj, pts, ex, _, tau = trajectory(x0)
    err = {f: float(np.linalg.norm(cam.project(traj[f])[0] - obs[f])) for f in fo}
    segs = []
    bounds = [f_first] + [e.f for e in events] + [f_last]
    for a, b in zip(bounds, bounds[1:]):
        e = [err[f] for f in fo if a <= f <= b]
        if e:
            segs.append(dict(f0=a, f1=b, n_obs=len(e), median_px=round(float(np.median(e)), 2),
                             max_px=round(float(np.max(e)), 2)))
    ev = [dict(f=e.f, kind=e.kind, pos=np.round(p, 3).tolist(), t=round(float(t), 3))
          for e, p, t in zip(events, pts, tau if n_tau else np.zeros(len(events)))]
    if n_spin:
        for sg, a in zip(segs[1 if f_first < events[0].f else 0:], ex):
            sg["spin_acc"] = np.round(a, 2).tolist()
    return RallyResult({f: np.round(p, 4).tolist() for f, p in sorted(traj.items())}, ev, err, segs,
                       float(sol.cost))


def trim_ends(fit: RallyResult, obs: dict, bad_px: float = 20.0, run: int = 3) -> dict:
    """``obs`` sin lo que el modelo no puede seguir fuera del juego: antes del primer evento (la bola en la mano del
    que saca, que no vuela) y después del último (la bola que cae al suelo y bota en él, o que alguien recoge).
    En cada extremo se busca, yendo desde el evento hacia fuera, la primera racha de ``run`` fotogramas vistos
    seguidos con error > ``bad_px``; se quita desde ahí. Dentro del juego no se toca nada."""
    if not fit.events:
        return obs
    first, last = fit.events[0]["f"], fit.events[-1]["f"]
    out = dict(obs)
    for fs in ([f for f in sorted(obs) if f > last], [f for f in sorted(obs, reverse=True) if f < first]):
        k = 0
        for i, f in enumerate(fs):
            k = k + 1 if fit.px_err.get(f, 0.0) > bad_px else 0
            if k >= run:
                for g in fs[i - run + 1:]:
                    out.pop(g, None)
                break
    return out


class _Local:
    """Coste de un tramo del peloteo: ajuste con solo las observaciones y eventos entre dos eventos de borde.
    Quitar o mover un evento cambia el coste casi solo cerca de él, así que las pruebas de ``select_events`` se
    comparan con ajustes pequeños (unos pocos eventos) en lugar del peloteo entero."""

    def __init__(self, cam, phys, obs, reach: int = 2):
        self.cam, self.phys, self.obs, self.reach = cam, phys, obs, reach
        self.fs = np.array(sorted(obs))
        self.cache = {}
        self.init = {}

    def window(self, ev, i):
        a = ev[i - self.reach].f if i - self.reach >= 0 else int(self.fs[0])
        b = ev[i + self.reach].f if i + self.reach < len(ev) else int(self.fs[-1])
        return a, b

    def cost(self, ev, a, b):
        sub = tuple((e.f, e.kind) for e in ev if a <= e.f <= b)
        key = (a, b, sub)
        if key not in self.cache:
            o = {f: v for f, v in self.obs.items() if a <= f <= b}
            es = [Event(f, k) for f, k in sub]
            if len(o) < 4 or not es:
                self.cache[key] = 0.0
            else:
                self.cache[key] = fit_rally(self.cam, self.phys, o, es, init=self.init).cost
        return self.cache[key]

    def delta(self, base, cand, i):
        """Cambio de coste al pasar de ``base`` a ``cand`` en la ventana de ``base`` alrededor del evento i."""
        a, b = self.window(base, i)
        return self.cost(cand, a, b) - self.cost(base, a, b)


def _init_of(res):
    return {(e["f"], e["kind"]): e["pos"] for e in res.events}


DOF = {"hit": 3, "bounce": 2, "net": 2}


def _retype(loc, ev, margin, log, per_dof: float = 3.0):
    """Para cada evento prueba los otros tipos (golpe/bote/red) con un ajuste local y se queda con el mejor si
    baja el coste más de ``margin``. Un golpe es un punto 3D libre y un bote uno en el plano de la mesa: el golpe
    siempre encaja igual o mejor, así que cada grado de libertad de más cuesta ``per_dof``.
    Devuelve (eventos, ¿cambió algo?)."""
    changed = False
    for i in range(len(ev)):
        trials = []
        for k in ("hit", "bounce", "net"):
            if k == ev[i].kind:
                continue
            cand = ev[:i] + [Event(ev[i].f, k)] + ev[i + 1:]
            trials.append((loc.delta(ev, cand, i) + per_dof * (DOF[k] - DOF[ev[i].kind]), k, cand))
        d, k, cand = min(trials, key=lambda x: x[0])
        if d < -margin:
            log(f"  {ev[i].kind} {ev[i].f} → {k} (coste local {d:+.1f})")
            ev, changed = cand, True
    return ev, changed


def select_events(cam: Camera, phys: Physics, obs: dict, events: list[Event], drop_cost: float = 6.0,
                  shift: int = 3, min_hit_z: float = 0.6, retype_margin: float | None = None,
                  serve_gap: int | None = 15, droppable: set | frozenset = frozenset(), log=lambda *a: None):
    """Elige los eventos con el propio ajuste 3D. (1) Quita, de uno en uno, el golpe o la red cuya eliminación
    menos empeora el coste, mientras empeore menos que ``drop_cost`` (un evento de más siempre baja el coste un
    poco: así se evita sobreajustar el ruido). (2) Mueve cada evento ±``shift`` fotogramas si baja el coste.
    Las pruebas de quitar y mover se evalúan con ajustes locales (``_Local``); el peloteo entero se reajusta solo
    al aceptar un cambio, arrancando en caliente."""
    ev = sorted(events, key=lambda e: e.f)
    best = fit_rally(cam, phys, obs, ev)
    loc = _Local(cam, phys, obs)
    loc.init = _init_of(best)

    def refit(new):
        r = fit_rally(cam, phys, obs, new, init=loc.init)
        loc.init.update(_init_of(r))
        return r

    # golpes imposibles: nadie golpea sobre el centro de la mesa. Junto a la red se prueba como toque de red;
    # si no, se quita el evento
    while True:
        bad = [i for i, e in enumerate(best.events) if e["kind"] == "hit" and abs(e["pos"][2]) < min_hit_z]
        if not bad:
            break
        i = bad[0]
        opts = [ev[:i] + ev[i + 1:]]
        if abs(best.events[i]["pos"][2]) < 0.3:
            opts.append(ev[:i] + [Event(ev[i].f, "net")] + ev[i + 1:])
        rs = [(refit(o), o) for o in opts]
        r, o = min(rs, key=lambda x: x[0].cost)
        log(f"  golpe imposible en {ev[i].f} (z = {best.events[i]['pos'][2]:+.2f} m): "
            f"{'red' if len(o) == len(ev) else 'se quita'}")
        ev, best = o, r
    if retype_margin is not None:
        ev, ch = _retype(loc, ev, retype_margin, log)
        if ch:
            best = refit(ev)
    while len(ev) > 2:
        # los botes no se quitan (bajan poco el coste: la bola en la mesa ya la explica casi el vuelo), salvo los
        # candidatos que solo vienen del audio (``droppable``)
        trials = [(loc.delta(ev, ev[:i] + ev[i + 1:], i), i) for i, e in enumerate(ev)
                  if e.kind != "bounce" or e.f in droppable]
        if not trials:
            break
        d, i = min(trials)
        if d >= drop_cost:
            break
        log(f"  quito {ev[i].kind} {ev[i].f} (coste local +{d:.1f})")
        ev = ev[:i] + ev[i + 1:]
        best = refit(ev)
    # toque de red que la cinemática no separó de un bote cercano: si la trayectoria pasa junto a la red por
    # debajo de la cinta (+ margen), se prueba a añadir un toque de red en esos fotogramas
    have_net = {e.f for e in ev if e.kind == "net"}
    near = [int(f) for f, p in best.ball.items() if abs(p[2]) < 0.12 and p[1] < NET_TOP_Y + 0.08
            and abs(p[0]) < NET_POST_X and all(abs(int(f) - g) > 3 for g in have_net)]
    if near:
        def net_allowed(f):
            """Tras botar en el campo del que recibe, la bola se aleja de la red: no puede tocarla. Solo vale
            si el evento anterior es un golpe, o un bote en el campo del que golpeó (el primer bote del saque)."""
            prev = [(e, p) for e, p in zip(ev, best.events) if e.f < f]
            if not prev or prev[-1][0].kind != "bounce":
                return True
            if len(prev) < 2 or prev[-2][0].kind != "hit":
                return False
            return np.sign(prev[-1][1]["pos"][2]) == np.sign(prev[-2][1]["pos"][2])

        trials = []
        for f in sorted(set(near)):
            if any(e.f == f for e in ev) or not net_allowed(f):
                continue
            cand = sorted(ev + [Event(f, "net")], key=lambda e: e.f)
            a, b = loc.window(cand, [e.f for e in cand].index(f))
            trials.append((loc.cost(cand, a, b) - loc.cost(ev, a, b), cand, f))  # con y sin la red
        if trials:
            d, cand, f = min(trials, key=lambda x: x[0])
            if d < -drop_cost:
                log(f"  añado red en {f} (coste local {d:+.1f})")
                ev = cand
                best = refit(ev)
    changed = False
    for i in range(len(ev)):
        lo = ev[i - 1].f + 2 if i else -10 ** 9
        hi = ev[i + 1].f - 2 if i + 1 < len(ev) else 10 ** 9
        for df in [d for k in range(1, shift + 1) for d in (k, -k)]:
            f = ev[i].f + df
            if not lo <= f <= hi:
                continue
            cand = ev[:i] + [Event(f, ev[i].kind)] + ev[i + 1:]
            d = loc.delta(ev, cand, i)
            if d < -0.5:
                log(f"  muevo {ev[i].kind} {ev[i].f} → {f} (coste local {d:+.1f})")
                ev, changed = cand, True
    if retype_margin is not None:
        ev, ch = _retype(loc, ev, retype_margin, log)
        changed |= ch
    # saque: el golpe queda tapado por la mano y la pala y la bola aparece 1–2 fotogramas después. Si el peloteo
    # empieza con un bote poco después de verse la bola, el golpe es justo antes de la primera observación
    f_first = min(obs)
    if serve_gap is not None and ev and ev[0].kind == "bounce" and ev[0].f - f_first <= serve_gap:
        log(f"  golpe de saque antes de la primera observación: {f_first - 1}")
        ev, changed = [Event(f_first - 1, "hit")] + ev, True
    if changed:
        best = refit(ev)
    return ev, best
