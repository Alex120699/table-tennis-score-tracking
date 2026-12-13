"""Simulador de vuelo de la bola: gravedad, arrastre cuadrático y botes en la mesa (SPEC §5.4)."""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from ..config import TABLE_HALF_L, TABLE_HALF_W, TABLE_Y, PhysicsCfg


@njit(cache=True)
def _fly(p0, v0, n, dt, substeps, g, k, e):
    """Euler explícito con gravedad, arrastre cuadrático y una aceleración extra constante ``e`` (efecto Magnus
    medio del vuelo: con efecto liftado la bola cae antes) (compilado). dt es por subpaso (con signo)."""
    out = np.empty((n + 1, 3))
    px, py, pz = p0[0], p0[1], p0[2]
    vx, vy, vz = v0[0], v0[1], v0[2]
    out[0, 0], out[0, 1], out[0, 2] = px, py, pz
    for i in range(n):
        for _ in range(substeps):
            s = math.sqrt(vx * vx + vy * vy + vz * vz)
            ax, ay, az = e[0] - k * s * vx, e[1] - g - k * s * vy, e[2] - k * s * vz
            px += vx * dt
            py += vy * dt
            pz += vz * dt
            vx += ax * dt
            vy += ay * dt
            vz += az * dt
        out[i + 1, 0], out[i + 1, 1], out[i + 1, 2] = px, py, pz
    return out, np.array([vx, vy, vz])


@njit(cache=True)
def _shoot(p0, p1, n, dt, substeps, g, k, e, v, iters, tol):
    """Newton con jacobiano por diferencias: velocidad en p0 para llegar a p1 tras n fotogramas."""
    h = 1e-6
    J = np.empty((3, 3))
    for _ in range(iters):
        out, _ = _fly(p0, v, n, dt, substeps, g, k, e)
        r = out[n] - p1
        if max(abs(r[0]), abs(r[1]), abs(r[2])) < tol:
            break
        for j in range(3):
            vv = v.copy()
            vv[j] += h
            o, _ = _fly(p0, vv, n, dt, substeps, g, k, e)
            J[:, j] = (o[n] - out[n]) / h
        if not (np.all(np.isfinite(J)) and np.all(np.isfinite(r))):
            return np.full(3, np.nan)  # vuelo imposible: quien llama lo trata como residuo grande
        v = v - np.linalg.solve(J, r)
    return v


@njit(cache=True)
def _flight(p0, v0, t0, n, tail, dt, substeps, g, k, e):
    """Como ``_fly`` pero con instantes que no caen en fotograma: avanza ``t0`` (fracción de fotograma, 0–1) hasta la
    primera muestra, toma n+1 muestras a fotograma entero (ninguna si n = -1) y avanza ``tail`` hasta el final.
    Los tramos parciales usan los mismos subpasos, más cortos, así que el resultado es suave en t0 y tail.
    Devuelve (muestras, posición final, velocidad final)."""
    out = np.empty((max(n + 1, 0), 3))
    px, py, pz = p0[0], p0[1], p0[2]
    vx, vy, vz = v0[0], v0[1], v0[2]
    for i in range(-1, n + 1):
        h = dt * t0 if i == -1 else (dt if i < n else dt * tail)
        if i >= 0:
            out[i, 0], out[i, 1], out[i, 2] = px, py, pz
        if h == 0.0:
            continue
        for _ in range(substeps):
            s = math.sqrt(vx * vx + vy * vy + vz * vz)
            ax, ay, az = e[0] - k * s * vx, e[1] - g - k * s * vy, e[2] - k * s * vz
            px += vx * h
            py += vy * h
            pz += vz * h
            vx += ax * h
            vy += ay * h
            vz += az * h
    return out, np.array([px, py, pz]), np.array([vx, vy, vz])


@njit(cache=True)
def _shoot_t(p0, p1, t0, n, tail, dt, substeps, g, k, e, v, iters, tol):
    """Newton: velocidad en p0 para llegar a p1 al final de un ``_flight``."""
    h = 1e-6
    J = np.empty((3, 3))
    for _ in range(iters):
        _, pe, _ = _flight(p0, v, t0, n, tail, dt, substeps, g, k, e)
        r = pe - p1
        if max(abs(r[0]), abs(r[1]), abs(r[2])) < tol:
            break
        for j in range(3):
            vv = v.copy()
            vv[j] += h
            _, o, _ = _flight(p0, vv, t0, n, tail, dt, substeps, g, k, e)
            J[:, j] = (o - pe) / h
        if not (np.all(np.isfinite(J)) and np.all(np.isfinite(r))):
            return np.full(3, np.nan)
        v = v - np.linalg.solve(J, r)
    return v


def _ex(extra):
    return np.zeros(3) if extra is None else np.asarray(extra, float).reshape(3)


class Physics:
    def __init__(self, cfg: PhysicsCfg, fps: float):
        self.cfg, self.fps = cfg, fps
        self.gvec = np.array([0.0, -cfg.g, 0.0])
        self.top = TABLE_Y + cfg.ball_radius  # altura del centro de la bola al botar

    def _acc(self, v):
        return self.gvec - self.cfg.drag_k * np.linalg.norm(v) * v

    def fly(self, p0, v0, n: int, sign: int = 1, extra=None):
        """Vuelo libre (sin botes) durante n fotogramas, hacia delante (sign=1) o atrás (sign=-1). ``extra``:
        aceleración adicional constante (m/s², efecto).

        Devuelve (posiciones (n+1, 3), velocidad final)."""
        c = self.cfg
        return _fly(np.asarray(p0, float).reshape(3), np.asarray(v0, float).reshape(3), int(n),
                    sign / self.fps / c.substeps, c.substeps, c.g, c.drag_k, _ex(extra))

    def shoot(self, p0, p1, n: int, extra=None) -> np.ndarray:
        """Velocidad en p0 para que el vuelo libre llegue a p1 tras n fotogramas."""
        c = self.cfg
        p0, p1 = np.asarray(p0, float).reshape(3), np.asarray(p1, float).reshape(3)
        t = n / self.fps
        v = (p1 - p0) / t
        v[1] += 0.5 * c.g * t
        return _shoot(p0, p1, int(n), 1 / self.fps / c.substeps, c.substeps, c.g, c.drag_k, _ex(extra), v, 30,
                      1e-9)

    def flight(self, p0, v0, t0: float, n: int, tail: float = 0.0, sign: int = 1, extra=None):
        """Vuelo desde un instante que no cae en fotograma (ver ``_flight``; tiempos en fotogramas)."""
        c = self.cfg
        return _flight(np.asarray(p0, float).reshape(3), np.asarray(v0, float).reshape(3), float(t0), int(n),
                       float(tail), sign / self.fps / c.substeps, c.substeps, c.g, c.drag_k, _ex(extra))

    def shoot_t(self, p0, p1, t0: float, n: int, tail: float, extra=None) -> np.ndarray:
        """Velocidad en p0 para llegar a p1 tras t0 + n + tail fotogramas (n = -1: solo t0)."""
        c = self.cfg
        p0, p1 = np.asarray(p0, float).reshape(3), np.asarray(p1, float).reshape(3)
        t = (t0 + max(n, 0) + tail) / self.fps
        v = (p1 - p0) / t
        v[1] += 0.5 * c.g * t
        return _shoot_t(p0, p1, float(t0), int(n), float(tail), 1 / self.fps / c.substeps, c.substeps, c.g,
                        c.drag_k, _ex(extra), v, 30, 1e-9)

    def simulate(self, p0, v0, n: int):
        """Vuelo con botes en la mesa durante n-1 fotogramas. Devuelve (posiciones (n, 3), botes)."""
        c = self.cfg
        p, v = np.array(p0, float), np.array(v0, float)
        out, bounces = [p.copy()], []
        dt = 1 / self.fps / c.substeps
        for _ in range(n - 1):
            for _ in range(c.substeps):
                a = self._acc(v)
                pn, vn = p + v * dt, v + a * dt
                if (pn[1] < self.top <= p[1] and abs(pn[0]) < TABLE_HALF_W and abs(pn[2]) < TABLE_HALF_L
                        and vn[1] < 0):
                    pn[1] = self.top
                    vn = np.array([vn[0] * c.friction, -vn[1] * c.restitution, vn[2] * c.friction])
                    bounces.append(pn.copy())
                p, v = pn, vn
            out.append(p.copy())
        return np.array(out), bounces
