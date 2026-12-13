"""Métricas de la ejecución (las de SPEC §3) y comprobaciones de regresión (SPEC §6)."""
from __future__ import annotations

import numpy as np


MAX_STEP_M = 0.25  # 0,25 m en 1/60 s = 15 m/s: por encima, un salto entre tramos (no un vuelo)


def ball_checks(scene: dict, max_step_m: float = MAX_STEP_M) -> dict:
    """Comprobaciones físicas del punto a partir de scene.json (SPEC §6, tests de regresión).

    - Lado de cada bote (saque: Z<0 y luego Z>0; resto: Z<0).
    - La tercera bola **cruza** el plano de la red: entre ``events.third`` y ``events.net`` hay dos fotogramas
      seguidos con Z<0 y luego Z≥0 unidos por un paso físico (≤ ``max_step_m``); la altura se interpola en Z=0.
      Un cambio de signo por un salto (como en scene_example.json, fotograma 428→429) no cuenta.
    - ``third_ball_gap_to_net_m``: el |Z| mínimo alcanzado por la tercera bola sin saltos (0 si cruza).
    - Saltos > ``max_step_m`` entre fotogramas consecutivos en toda la escena.
    """
    ev, b = scene["events"], scene["bounces"]
    ball = scene["ball"]
    checks = dict(
        serve_bounce1_far_side=b[0][2] < 0,  # 1er bote del saque en Z<0 (campo del que saca, lejano)
        serve_bounce2_near_side=b[1][2] > 0,  # 2º bote en Z>0
        return_bounce_far_side=b[2][2] < 0,  # el resto bota en Z<0
    )
    step = lambda k: np.linalg.norm(np.subtract(ball[k], ball[k - 1])) / 1000  # noqa: E731
    f3, fn = ev["third"], ev["net"]
    cross, gap = None, None
    for k in range(f3, fn + 1):
        if not ball[k] or (k > f3 and (not ball[k - 1] or step(k) > max_step_m)):
            continue
        gap = abs(ball[k][2]) / 1000 if gap is None else min(gap, abs(ball[k][2]) / 1000)
        if cross is None and k > f3 and ball[k - 1][2] < 0 <= ball[k][2]:
            a, c = np.array(ball[k - 1], float), np.array(ball[k], float)
            t = -a[2] / (c[2] - a[2])
            cross = (k, float(a[1] + t * (c[1] - a[1])) / 1000)
    checks["third_ball_crosses_net"] = cross is not None
    checks["third_ball_net_height_m"] = None if cross is None else round(cross[1], 3)
    checks["third_ball_gap_to_net_m"] = None if gap is None else round(gap, 3)
    jumps = [(k, round(float(step(k)), 3)) for k in range(1, len(ball)) if ball[k] and ball[k - 1]]
    checks["max_frame_jump"] = list(max(jumps, key=lambda j: j[1])) if jumps else None
    checks["frame_jumps_over_0.25m"] = [list(j) for j in jumps if j[1] > max_step_m]
    return checks


def format_report(r: dict) -> str:
    L = []
    c = r.get("calibration")
    if c:
        L.append(f"Calibración: error medio {c['mean_error_px']:.2f} px (máx {c['max_error_px']:.2f}), "
                 f"focal {c['focal']:.0f} px, cámara en {c['camera_position']} m")
    g = r.get("registration")
    if g:
        L.append(f"Registro: desplazamiento mediano {g['median_disp_px']:.2f} px, p95 {g['p95_disp_px']:.2f}, "
                 f"máx {g['max_disp_px']:.2f} px en {g['frames']} fotogramas")
    p = r.get("pose")
    if p:
        L.append("Pose: " + ", ".join(f"{k} {v}/{p['frames']}" for k, v in p["detected"].items()))
    s = r.get("segments")
    if s:
        L.append("Bola (error de reproyección por tramo):")
        for seg in s:
            extra = ", ".join(f"{k}={_fmt(v)}" for k, v in seg["info"].items())
            L.append(f"  {seg['name']:18s} {seg['f0']:4d}-{seg['f1']:<4d} obs {seg['n_obs']:2d}  "
                     f"mediana {seg['median_px']:5.1f}px  máx {seg['max_px']:6.1f}px  {extra}")
    b = r.get("ball_checks")
    if b:
        L.append("Comprobaciones: " + ", ".join(f"{k}={_fmt(v)}" for k, v in b.items()))
    return "\n".join(L)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.3f}"
    if isinstance(v, list):
        return str(np.round(v, 2).tolist())
    return str(v)
