"""Vídeo explicativo (~30 s) de cómo Spinline pasa del vídeo de una cámara a la bola en 3D.

    tt3d\\.venv\\Scripts\\python.exe docs\\video_explicativo.py   ->   docs/como_funciona_spinline.mp4

Todo está dibujado (sin imágenes de jugadores). Las cifras salen del código del proyecto:
BallNet (U-Net, 3 fotogramas -> mapa de calor), calibración con 6 clics (solvePnP + barrido de focal),
100.000 peloteos sintéticos (gravedad, rozamiento, efecto, botes) proyectados con ESA cámara,
LiftNet (transformer de 6 capas, 12 épocas, ~30 min) y ajuste físico por punto.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

OUT = Path(__file__).resolve().parent / "como_funciona_spinline.mp4"
FPS, W, H = 30, 1280, 720
SCENES = [("detect", 6.5), ("calib", 5.5), ("synth", 6.5), ("train", 6.5), ("match", 5.5), ("end", 2.0)]

BG, SURF, BORDER = "#0a0a09", "#141413", "#2a2a27"
TXT, TXT2, MUTED = "#f5f5f0", "#a9a9a0", "#6f6f68"
Y, VIO, RED, CYAN = "#f4ff5a", "#7c8cff", "#ff6b5e", "#38bdf8"
TABLE_BLUE = "#1f4f8f"

for f in ("C:/Windows/Fonts/bahnschrift.ttf", "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/consolab.ttf"):
    if Path(f).is_file():
        fm.fontManager.addfont(f)
HEAD = dict(family="Bahnschrift")
MONO = dict(family="Consolas")

L, WD = 1.37, 0.7625  # medio largo y medio ancho de la mesa (m)
rng = np.random.default_rng(7)


# --------------------------------------------------------------------------- geometría y física
def camera(pos, target, f):
    pos, target = np.array(pos, float), np.array(target, float)
    fwd = target - pos
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    return pos, np.stack([right, up, fwd]), f


def project(cam, pts):
    pos, R, f = cam
    p = (np.atleast_2d(pts) - pos) @ R.T
    return np.stack([f * p[:, 0] / p[:, 2], f * p[:, 1] / p[:, 2]], 1)


CAM_VIDEO = camera((0.4, -4.2, 1.9), (0, 0, 0.1), 1.0)     # la del vídeo: lateral, como en el club
CAM_3D = camera((-3.6, -3.4, 3.0), (0.2, 0, 0.15), 1.0)     # vista "en 3D", en diagonal y desde arriba


def to_panel(uv, box, scale, center=(0, 0)):
    x0, y0, w, h = box
    return np.stack([x0 + w / 2 + (uv[:, 0] - center[0]) * scale, y0 + h / 2 + (uv[:, 1] - center[1]) * scale], 1)


def simulate_shot(start, vel, spin, dt=1 / 120):
    """Gravedad + rozamiento cuadrático + efecto (aceleración constante) + un bote en el campo contrario."""
    target = -np.sign(start[0])
    p, v, out, bounces = np.array(start, float), np.array(vel, float), [], []
    restit, fric = rng.uniform(0.78, 0.95), rng.uniform(0.6, 0.95)
    for _ in range(400):
        a = np.array([0, 0, -9.81]) - 0.12 * np.linalg.norm(v) * v + spin
        v = v + a * dt
        p = p + v * dt
        if p[2] < 0 and abs(p[0]) < L and abs(p[1]) < WD and v[2] < 0 and not bounces and np.sign(p[0]) == target:
            p[2], v[2], v[:2] = 0, -v[2] * restit, v[:2] * fric
            bounces.append(p.copy())
        out.append(p.copy())
        if abs(p[0]) > L + 0.45 or p[2] < -0.6 or (bounces and p[0] * target > L * 0.6 and p[2] > 0.35):
            break
    return np.array(out), bounces


def random_rally(n_shots=None):
    n_shots = n_shots or rng.integers(2, 5)
    pts, bounces, side = [], [], rng.choice([-1, 1])
    for _ in range(n_shots):
        start = (side * rng.uniform(1.45, 1.8), rng.uniform(-0.5, 0.5), rng.uniform(0.15, 0.35))
        vel = (-side * rng.uniform(6.0, 8.5), rng.uniform(-0.6, 0.6), rng.uniform(1.2, 2.2))
        spin = np.array([0, 0, rng.normal(0, 4)])
        traj, b = simulate_shot(start, vel, spin)
        pts.append(traj)
        bounces += b
        side = -side
    return np.concatenate(pts), bounces


TABLE = np.array([[-L, -WD, 0], [L, -WD, 0], [L, WD, 0], [-L, WD, 0]])
NET = np.array([[0, -WD - 0.15, 0], [0, WD + 0.15, 0], [0, WD + 0.15, 0.1525], [0, -WD - 0.15, 0.1525]])
CLICKS = np.array([[-L, -WD, 0], [L, -WD, 0], [L, WD, 0], [-L, WD, 0], [0, -WD - 0.15, 0.1525], [0, WD + 0.15, 0.1525]])

DEMO_RALLY, DEMO_BOUNCES = random_rally(4)
SYNTH = [random_rally() for _ in range(60)]
MATCH = [random_rally() for _ in range(26)]


# --------------------------------------------------------------------------- dibujo
def card(ax, box, label=None):
    x, y, w, h = box
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=SURF, ec=BORDER, lw=1.2))
    if label:
        ax.add_patch(Rectangle((x + 0.25, y + h - 0.39), 0.09, 0.09, fc=Y, ec="none"))
        ax.text(x + 0.45, y + h - 0.35, label.upper(), color=TXT2, fontsize=10, va="center", **MONO)


def draw_table(ax, cam, box, scale, center, alpha=1.0, net=True, edge=TXT):
    t = to_panel(project(cam, TABLE), box, scale, center)
    ax.add_patch(Polygon(t, closed=True, fc=TABLE_BLUE, ec=edge, lw=1.6, alpha=alpha))
    mid = to_panel(project(cam, np.array([[-L, 0, 0], [L, 0, 0]])), box, scale, center)
    ax.plot(mid[:, 0], mid[:, 1], color=edge, lw=0.8, alpha=0.6 * alpha)
    if net:
        n = to_panel(project(cam, NET), box, scale, center)
        ax.add_patch(Polygon(n, closed=True, fc="#ffffff22", ec=CYAN, lw=1.2, alpha=alpha))


def title(ax, step, text, sub):
    ax.text(0.5, 8.35, f"{step}", color=BG, fontsize=13, va="center", ha="center", **HEAD,
            bbox=dict(boxstyle="round,pad=0.35", fc=Y, ec="none"))
    ax.text(0.95, 8.35, text, color=TXT, fontsize=24, va="center", **HEAD)
    ax.text(0.95, 7.85, sub, color=TXT2, fontsize=12, va="center", **MONO)


def ease(x):
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


VID_BOX = (0.4, 1.0, 7.4, 6.2)
R3_BOX = (8.2, 1.0, 7.4, 6.2)
ENVELOPE = np.array([[x, y, z] for x in (-1.9, 1.9) for y in (-0.95, 0.95) for z in (0, 0.75)])


def fit(cam, box, pts, pad=0.1, top=0.7, bottom=0.6):
    """Escala y centro para que ``pts`` proyectados quepan en la tarjeta ``box`` (sin tapar su título)."""
    uv = project(cam, pts)
    lo, hi = uv.min(0), uv.max(0)
    x, y, w, h = box
    iw, ih = w * (1 - 2 * pad), h - top - bottom
    scale = min(iw / (hi[0] - lo[0]), ih / (hi[1] - lo[1]))
    c = (lo + hi) / 2 - np.array([0, (bottom - top) / 2 / scale])
    return scale, tuple(c)


VID_SCALE, VID_CENTER = fit(CAM_VIDEO, VID_BOX, ENVELOPE)
R3_SCALE, R3_CENTER = fit(CAM_3D, R3_BOX, ENVELOPE)
CAL_SCALE, CAL_CENTER = fit(CAM_3D, R3_BOX, np.vstack([ENVELOPE, CAM_VIDEO[0]]))
TR_BOX = (7.9, 2.6, 4.2, 4.2)
TR_SCALE, TR_CENTER = fit(CAM_3D, TR_BOX, ENVELOPE, pad=0.02, top=0.1, bottom=0.1)
MT_SCALE, MT_CENTER = fit(CAM_3D, VID_BOX, ENVELOPE)


def scene_detect(ax, t, d):
    title(ax, 1, "Detectar la bola en el vídeo", "BallNet · red U-Net propia · 3 fotogramas seguidos → dónde está la bola")
    card(ax, VID_BOX, "vídeo de la cámara (2D)")
    draw_table(ax, CAM_VIDEO, VID_BOX, VID_SCALE, VID_CENTER)
    n = int(len(DEMO_RALLY) * min(1, t / (d * 0.85)))
    uv = to_panel(project(CAM_VIDEO, DEMO_RALLY[: max(n, 1)]), VID_BOX, VID_SCALE, VID_CENTER)
    ax.plot(uv[:, 0], uv[:, 1], ".", color=Y, ms=3, alpha=0.8)
    ball = uv[-1]
    ax.add_patch(Circle(ball, 0.09, fc="white", ec="none"))
    ax.add_patch(Circle(ball, 0.28, fc="none", ec=Y, lw=1.5))

    # la red: 3 recortes -> U -> mapa de calor
    card(ax, R3_BOX, "qué hace la red")
    for k in range(3):
        bx = (8.55 + k * 0.22, 4.25 - k * 0.22, 1.7, 1.3)
        ax.add_patch(Rectangle(bx[:2], bx[2], bx[3], fc="#1b1b19", ec=TXT2, lw=1))
    ax.text(9.45, 2.7, "t−1 · t · t+1", color=TXT2, fontsize=10, ha="center", **MONO)
    ax.add_patch(Circle((8.55 + 2 * 0.22 + 0.85 + 0.15 * np.sin(t * 3), 3.81 + 0.65 + 0.1 * np.cos(t * 3)), 0.06, fc="white"))
    xs = np.linspace(11.0, 13.2, 7)
    hs = [1.9, 1.4, 0.95, 0.6, 0.95, 1.4, 1.9]
    pulse = int(t * 6) % 7
    for i, (x, hh) in enumerate(zip(xs, hs)):
        ax.add_patch(Rectangle((x - 0.12, 4.3 - hh / 2), 0.24, hh, fc=Y if i == pulse else "#2b2b27", ec=BORDER))
    ax.text(12.1, 2.7, "U-Net · 0,9 M parámetros", color=TXT2, fontsize=10, ha="center", **MONO)
    gx, gy = np.meshgrid(np.linspace(-1, 1, 60), np.linspace(-1, 1, 45))
    cx, cy = 0.5 * np.sin(t * 1.3), 0.3 * np.cos(t * 1.1)
    heat = np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / 0.02)
    ax.imshow(heat, extent=(13.75, 15.35, 3.6, 4.95), cmap="inferno", origin="lower", zorder=3)
    ax.text(14.55, 2.7, "mapa de calor", color=TXT2, fontsize=10, ha="center", **MONO)
    for a, b in [((10.5, 4.3), (10.8, 4.3)), ((13.4, 4.3), (13.65, 4.3))]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.5))
    ax.text(8.6, 1.9, "Se entrena una vez con miles de fotogramas etiquetados\ny sirve para todos los partidos.",
            color=TXT, fontsize=11.5, va="center", **MONO)


def scene_calib(ax, t, d):
    title(ax, 2, "Calibrar la cámara", "6 clics: 4 esquinas + lo alto de los 2 postes de la red → posición y focal de la cámara")
    card(ax, VID_BOX, "6 clics en el vídeo")
    draw_table(ax, CAM_VIDEO, VID_BOX, VID_SCALE, VID_CENTER, alpha=0.75, edge=TXT2)
    pts = to_panel(project(CAM_VIDEO, CLICKS), VID_BOX, VID_SCALE, VID_CENTER)
    shown = int(min(6, t / 0.45))
    for i in range(shown):
        c = Y if i < 4 else CYAN
        ax.add_patch(Circle(pts[i], 0.15, fc="none", ec=c, lw=2))
        ax.text(pts[i][0], pts[i][1] + 0.3, str(i + 1), color=c, fontsize=11, ha="center", **HEAD)
    if t > 3.0:
        draw_table(ax, CAM_VIDEO, VID_BOX, VID_SCALE, VID_CENTER, alpha=ease((t - 3.0) / 0.6) * 0.9, edge=Y)
        ax.text(0.75, 1.4, "la mesa reproyectada encaja: error ≈ 3–6 px en 4K", color=Y, fontsize=11, **MONO)

    card(ax, R3_BOX, "la cámara, en 3D")
    draw_table(ax, CAM_3D, R3_BOX, CAL_SCALE, CAL_CENTER)
    k = ease((t - 2.6) / 1.5)
    if k > 0:
        cpos = project(CAM_3D, np.array(CAM_VIDEO[0]))
        cp = to_panel(cpos, R3_BOX, CAL_SCALE, CAL_CENTER)[0]
        corners = to_panel(project(CAM_3D, CLICKS[:4]), R3_BOX, CAL_SCALE, CAL_CENTER)
        for c in corners:
            ax.plot([cp[0], cp[0] + (c[0] - cp[0]) * k], [cp[1], cp[1] + (c[1] - cp[1]) * k], color=Y, lw=1, alpha=0.7)
        ax.add_patch(Polygon([cp + (-0.25, -0.18), cp + (0.25, -0.18), cp + (0.25, 0.18), cp + (-0.25, 0.18)],
                             fc=Y, ec="none"))
        ax.text(cp[0], cp[1] + 0.35, "cámara", color=Y, fontsize=11, ha="center", **MONO)
    ax.text(8.6, 1.6, "solvePnP + barrido de la focal", color=TXT, fontsize=11.5, **MONO)


def scene_synth(ax, t, d):
    title(ax, 3, "Simular 100.000 peloteos", "física: gravedad · rozamiento del aire · efecto · botes con restitución al azar")
    card(ax, R3_BOX, "peloteos inventados, en 3D")
    card(ax, VID_BOX, "…vistos desde TU cámara (con ruido y huecos)")
    draw_table(ax, CAM_3D, R3_BOX, R3_SCALE, R3_CENTER)
    draw_table(ax, CAM_VIDEO, VID_BOX, VID_SCALE, VID_CENTER)
    k = int(t / d * len(SYNTH) * 1.15)
    for j in range(max(0, k - 14), min(k + 1, len(SYNTH))):
        traj, _ = SYNTH[j]
        age = k - j
        alpha = 1.0 if age == 0 else max(0.08, 0.5 - age * 0.035)
        color = Y if age == 0 else VIO
        p3 = to_panel(project(CAM_3D, traj), R3_BOX, R3_SCALE, R3_CENTER)
        ax.plot(p3[:, 0], p3[:, 1], color=color, lw=1.6 if age == 0 else 1, alpha=alpha)
        if age == 0:
            uv = project(CAM_VIDEO, traj[::3]) + rng.normal(0, 0.004, (len(traj[::3]), 2))
            keep = rng.random(len(uv)) > 0.15
            p2 = to_panel(uv[keep], VID_BOX, VID_SCALE, VID_CENTER)
            ax.plot(p2[:, 0], p2[:, 1], ".", color=Y, ms=4)
    count = int(100000 * ease(t / d))
    ax.text(8.0, 0.45, f"{count:>7,}".replace(",", ".") + " / 100.000 peloteos", color=Y, fontsize=16, ha="center", **HEAD)


def scene_train(ax, t, d):
    title(ax, 4, "Entrenar la red 3D para tu cámara", "LiftNet: transformer de 6 capas · de la bola en 2D de todo el punto → 3D + botes y golpes")
    card(ax, (0.4, 1.0, 15.2, 6.2))
    # entrada: fichas 2D
    for i in range(10):
        y0 = 6.2 - i * 0.48
        ax.add_patch(Rectangle((0.9, y0), 1.6, 0.36, fc="#1b1b19", ec=BORDER))
        ax.text(1.7, y0 + 0.18, f"u,v · {'sí' if i % 4 else 'no'}", color=TXT2, fontsize=9, ha="center", va="center", **MONO)
    ax.text(1.7, 1.3, "bola 2D\n(visible o no)", color=TXT2, fontsize=10, ha="center", **MONO)
    # capas
    pulse = int(t * 5) % 6
    for i in range(6):
        ax.add_patch(FancyBboxPatch((3.4 + i * 0.62, 2.2), 0.45, 4.2, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=Y if i == pulse else "#2b2b27", ec=BORDER))
    ax.text(5.1, 1.3, "6 capas de atención", color=TXT2, fontsize=10, ha="center", **MONO)
    for a, b in [((2.7, 4.3), (3.25, 4.3)), ((7.25, 4.3), (7.8, 4.3))]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="->", color=TXT2, lw=1.5))
    # salida: trayectoria 3D predicha frente a la real
    box = TR_BOX
    traj, bnc = SYNTH[3]
    epoch = 1 + int(11 * ease(t / (d * 0.9)))
    err = 0.35 * np.exp(-0.38 * (epoch - 1))
    draw_table(ax, CAM_3D, box, TR_SCALE, TR_CENTER)
    real = to_panel(project(CAM_3D, traj), box, TR_SCALE, TR_CENTER)
    noisy = traj + err * np.stack([np.sin(np.linspace(0, 9, len(traj))), np.cos(np.linspace(0, 7, len(traj))),
                                   0.6 * np.sin(np.linspace(0, 5, len(traj)))], 1)
    pred = to_panel(project(CAM_3D, noisy), box, TR_SCALE, TR_CENTER)
    ax.plot(real[:, 0], real[:, 1], "--", color=TXT2, lw=1)
    ax.plot(pred[:, 0], pred[:, 1], color=Y, lw=2)
    for b in bnc:
        bp = to_panel(project(CAM_3D, b), box, TR_SCALE, TR_CENTER)[0]
        ax.add_patch(Circle(bp, 0.1, fc=RED, ec="none"))
    ax.text(10.0, 2.1, "— predicha   - - real   ● bote", color=TXT2, fontsize=10, ha="center", **MONO)
    # curva de error
    ax.add_patch(Rectangle((12.6, 2.6), 2.7, 3.6, fc="#0f0f0e", ec=BORDER))
    e = np.arange(1, epoch + 1)
    curve = 0.35 * np.exp(-0.38 * (e - 1))
    ax.plot(12.75 + (e - 1) / 11 * 2.4, 2.8 + curve / 0.35 * 3.0, color=Y, lw=2, marker="o", ms=3)
    ax.text(13.95, 6.45, f"época {epoch}/12", color=TXT, fontsize=12, ha="center", **HEAD)
    ax.text(13.95, 2.1, f"error 3D ≈ {max(err, 0.064) * 100:.0f} cm", color=Y, fontsize=11, ha="center", **MONO)
    ax.text(8.0, 0.45, "Solo con datos simulados · ~30 min en la GPU · una vez por cada colocación de cámara",
            color=TXT, fontsize=12, ha="center", **MONO)


def scene_match(ax, t, d):
    title(ax, 5, "En un partido real", "bola 2D → red 3D → ajuste físico punto a punto → botes, golpes, velocidad")
    card(ax, VID_BOX, "cada punto, reconstruido en 3D")
    card(ax, R3_BOX, "dónde bota cada bola")
    draw_table(ax, CAM_3D, VID_BOX, MT_SCALE, MT_CENTER)
    k = min(len(MATCH) - 1, int(t / d * len(MATCH) * 1.1))
    traj, _ = MATCH[k]
    frac = (t / d * len(MATCH) * 1.1) % 1
    n = max(2, int(len(traj) * frac))
    p = to_panel(project(CAM_3D, traj[:n]), VID_BOX, MT_SCALE, MT_CENTER)
    ax.plot(p[:, 0], p[:, 1], color=Y, lw=2)
    ax.add_patch(Circle(p[-1], 0.08, fc="white"))
    # mapa cenital de botes
    x0, y0, w, h = 8.9, 2.0, 6.0, 3.4
    ax.add_patch(Rectangle((x0, y0), w, h, fc=TABLE_BLUE, ec=TXT, lw=1.5))
    ax.plot([x0 + w / 2] * 2, [y0 - 0.15, y0 + h + 0.15], color=CYAN, lw=2)
    ax.plot([x0, x0 + w], [y0 + h / 2] * 2, color=TXT, lw=0.7, alpha=0.5)
    shots = 0
    for j in range(k + 1):
        for b in MATCH[j][1]:
            if j == k and frac < 0.5:
                continue
            bx, by = x0 + (b[0] + L) / (2 * L) * w, y0 + (b[1] + WD) / (2 * WD) * h
            ax.add_patch(Circle((bx, by), 0.09, fc=Y if b[0] > 0 else VIO, ec="none", alpha=0.85))
        shots += len(MATCH[j][1])
    ax.text(x0 + w / 2, 1.45, f"{k + 1} puntos · {shots} botes", color=TXT, fontsize=13, ha="center", **HEAD)
    ax.text(8.0, 0.45, "Salen: botes por zona · golpes por punto · derecha/revés (con la pose) · velocidad",
            color=TXT, fontsize=12, ha="center", **MONO)


def scene_end(ax, t, d):
    a = ease(t / 0.6)
    ax.add_patch(FancyBboxPatch((6.55, 4.15), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.18", fc=Y, ec="none", alpha=a))
    ax.add_patch(Circle((7.2, 4.62), 0.11, fc=BG, alpha=a))
    ax.plot([6.68, 7.32], [4.3, 4.3], color=BG, lw=3, alpha=a)
    ax.text(7.65, 4.6, "Spinline", color=TXT, fontsize=40, va="center", alpha=a, **HEAD)
    ax.text(8.0, 3.35, "del vídeo de un móvil a la bola en 3D", color=TXT2, fontsize=14, ha="center", alpha=a, **MONO)


DRAW = {"detect": scene_detect, "calib": scene_calib, "synth": scene_synth, "train": scene_train,
        "match": scene_match, "end": scene_end}


def main() -> None:
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes((0, 0, 1, 1))
    writer = FFMpegWriter(fps=FPS, codec="libx264", bitrate=6000,
                          extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"])
    total = sum(d for _, d in SCENES)
    with writer.saving(fig, str(OUT), dpi=100):
        for i in range(int(total * FPS)):
            t = i / FPS
            for name, d in SCENES:
                if t < d:
                    break
                t -= d
            ax.clear()
            ax.set_xlim(0, 16)
            ax.set_ylim(0, 9)
            ax.axis("off")
            ax.add_patch(Rectangle((0, 0), 16, 9, fc=BG, ec="none", zorder=-5))
            DRAW[name](ax, t, d)
            # fundido entre escenas
            fade = min(1.0, t / 0.25, (d - t) / 0.25) if name != "end" else min(1.0, t / 0.25)
            if fade < 1:
                ax.add_patch(Rectangle((0, 0), 16, 9, fc=BG, ec="none", alpha=1 - fade, zorder=50))
            writer.grab_frame(facecolor=BG)
            if i % 60 == 0:
                print(f"{i}/{int(total * FPS)}", flush=True)
    print("Vídeo:", OUT)


if __name__ == "__main__":
    main()
