"""Reconstrucción 3D de todos los puntos de un partido (pasos 3–4 encadenados).

    tt3d match3d configs/PARTIDO.match.yaml --run runs/PARTIDO [--points 0,1,5]

Por cada punto de ``points.json``: cadena principal de la bola (``ball/link.py``) sobre las detecciones de la
red, eventos por cinemática (``events/kinematics.py``) elegidos y colocados con el ajuste 3D
(``ball/rally.select_events``) y la escena para el visor. Escribe ``points/<id>/scene.json`` (formato del
visor), ``points/<id>/fit.json`` y un resumen ``match3d.json`` con tiempos y calidad por punto.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from .ball.link import link, whole
from .ball.physics import Physics
from .ball.rally import Event, fit_rally, select_events, trim_ends
from .calib.table import calibrate
from .config import PhysicsCfg
from .events.kinematics import detect
from .io.stream import stream_info
from .scene.export import camera_view

LABEL = {"hit": ("Golpe", "b"), "bounce": ("Bote", "r"), "net": ("Red", "n")}


def point_scene(fit, F0: int, F1: int, fps: float, camera: dict) -> dict:
    n = F1 - F0 + 1
    ball = [None] * n
    for f, p in fit.ball.items():
        if F0 <= int(f) <= F1:
            ball[int(f) - F0] = [int(round(v * 1000)) for v in p]
    ev = [dict(f=e["f"] - F0, label=LABEL[e["kind"]][0], c=LABEL[e["kind"]][1]) for e in fit.events
          if e["kind"] != "bounce"]
    bl = [dict(f=e["f"] - F0, p=e["pos"]) for e in fit.events if e["kind"] == "bounce"]
    return dict(fps=fps, n=n, players={}, ball=ball, events={}, bounces=[], event_list=ev, bounce_list=bl,
                camera=camera, frame0=F0)


def _finite(fit) -> bool:
    """El ajuste puede divergir (bola en NaN) sin lanzar error: eso cuenta como fallo."""
    return all(np.all(np.isfinite(v)) for v in fit.ball.values()) and bool(fit.ball)


def clip(src, dst, F0: int, n: int, fps: float) -> None:
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{F0 / fps:.4f}", "-i", str(src), "-frames:v",
                    str(n), "-vf", "scale=960:-2", "-c:v", "libx264", "-crf", "24", "-c:a", "aac", "-b:a", "64k",
                    str(dst)], check=True)


def _one_point(args):
    """Un punto (se ejecuta en un proceso aparte). Devuelve la fila del resumen."""
    p, det, cfg, run_dir, clip_src, viewer_src, fps, W, H, lift_ev = args
    run_dir = Path(run_dir)
    d = run_dir / "points" / str(p["id"])
    done = d / "row.json"
    if done.exists():
        return json.loads(done.read_text())
    t0 = time.time()
    s = cfg.zone.scale  # detecciones a la resolución de trabajo → píxeles del vídeo original
    cam, _ = calibrate(cfg.calibration, W, H)
    phys = Physics(PhysicsCfg(), fps)
    row = dict(id=p["id"], winner=p.get("winner"), score_after=p.get("score_after"))
    chains = link(det, p["f_start"] - 30, p["f_end"] + 30)
    if not chains:
        return dict(row, status="sin_bola")
    m = whole(chains)
    obs = {f: (v[0] * s, v[1] * s) for f, v in m.frames.items()}
    k = []
    source = "kinematics"
    try:
        fit = None
        if lift_ev:  # eventos de la red primero 3D → ajuste físico con ellos tal cual
            E = [Event(f, kind) for f, kind in lift_ev if min(obs) <= f <= max(obs)]
            try:
                fit = fit_rally(cam, phys, obs, E)
                source = "lift"
                if not _finite(fit):
                    fit = None
            except Exception:  # noqa: BLE001  si falla, como antes
                fit = None
        if fit is None:
            k = detect(obs, cam, H)
            source = "kinematics"
            _, fit = select_events(cam, phys, obs, [Event(e.f, e.kind) for e in k])
            if not _finite(fit):
                raise ValueError("ajuste divergente (NaN)")
        n_obs = len(obs)
        for _ in range(3):  # fuera del juego (bola en la mano, caída al suelo) el modelo no vale: se recorta
            cut = trim_ends(fit, obs)
            if len(cut) == len(obs) or len(cut) < 8:
                break
            again = fit_rally(cam, phys, cut, [Event(e["f"], e["kind"]) for e in fit.events
                                               if min(cut) - 2 <= e["f"] <= max(cut) + 2])
            if not _finite(again):
                break
            obs, fit = cut, again
    except Exception as e:  # noqa: BLE001  un punto que falla no para el partido
        return dict(row, status="error", error=str(e)[:200])
    err = np.array(list(fit.px_err.values()))
    F0, F1 = min(p["f_start"], m.start), max(p["f_end"], m.end)
    (d / "viewer").mkdir(parents=True, exist_ok=True)
    scene = point_scene(fit, F0, F1, fps, camera_view(cam, H))
    (d / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    (d / "fit.json").write_text(json.dumps(dict(chain=[m.start, m.end, len(m.frames)], events=fit.events,
                                                 segments=fit.segments, kin=[e.__dict__ for e in k],
                                                 source=source, lift_events=lift_ev),
                                           default=float))
    if viewer_src:
        shutil.copy(Path(viewer_src) / "index.html", d / "viewer" / "index.html")
        shutil.copy(d / "scene.json", d / "viewer" / "poses.json")
        if clip_src and not (d / "viewer" / "punto.mp4").exists():
            clip(clip_src, d / "viewer" / "punto.mp4", F0, F1 - F0 + 1, fps)
    kinds = [e["kind"] for e in fit.events]
    row.update(status="ok", source=source, seconds=round(time.time() - t0, 1), frames=[F0, F1], chain_frames=len(m.frames),
               coverage=round(len(m.frames) / (m.end - m.start + 1), 2),
               events="".join({"hit": "G", "bounce": "b", "net": "R"}[k] for k in kinds),
               hits=kinds.count("hit"), bounces=kinds.count("bounce"), nets=kinds.count("net"),
               px_median=round(float(np.median(err)), 1), px_p90=round(float(np.percentile(err, 90)), 1))
    row["trimmed"] = n_obs - len(obs)
    row["flags"] = [f for f, c in (("reproyeccion_alta", row["px_median"] > 8),
                                   ("pocos_eventos", len(kinds) < 3)) if c]
    done.write_text(json.dumps(row))
    return row


def run_match3d(cfg, run_dir, points=None, clip_src: str | None = None, viewer_src: Path | None = None,
                workers: int = 12, log=print) -> dict:
    """Todos los puntos en paralelo (``workers`` procesos); los ya hechos (``points/<id>/row.json``) se reutilizan."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    run_dir = Path(run_dir)
    info = stream_info(cfg.video)
    cam, cinfo = calibrate(cfg.calibration, info.width, info.height)
    det_path = run_dir / f"detections_{Path(cfg.ball_model).stem}.json"
    det = {int(k): v for k, v in json.loads(det_path.read_text())["detections"].items()}
    P = json.loads((run_dir / "points.json").read_text(encoding="utf-8"))["points"]
    P = [p for p in P if points is None or p["id"] in points]
    lift = {}
    if cfg.lift_model:  # la red va en la GPU, una vez por punto, en este proceso
        from .lift.infer import lift_chain
        from .lift.net import load as load_lift
        net = load_lift(cfg.lift_model)
        table = np.asarray(cfg.calibration.image_points, float) / cfg.zone.scale
        for p in P:
            ch = link(det, p["f_start"] - 30, p["f_end"] + 30)
            if ch:
                ev, _, _, _ = lift_chain(net, {f: v[:2] for f, v in whole(ch).frames.items()}, table=table)
                lift[p["id"]] = [(f, k) for f, k, _ in ev]
        log(f"  red primero 3D: eventos de {len(lift)} puntos")
    jobs = []
    for p in P:
        sl = {f: det[f] for f in range(p["f_start"] - 30, p["f_end"] + 31) if f in det}
        jobs.append((p, sl, cfg, str(run_dir), clip_src, str(viewer_src) if viewer_src else None, info.fps,
                     info.width, info.height, lift.get(p["id"])))
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(_one_point, j) for j in jobs]
        for fu in as_completed(futs):
            r = fu.result()
            rows.append(r)
            log(f"  punto {r['id']}: {r.get('events', r['status'])} · {r.get('px_median')} px · "
                f"{r.get('seconds')} s  ({len(rows)}/{len(jobs)})")
    rows.sort(key=lambda r: r["id"])
    res = dict(calibration=cinfo, seconds=round(time.time() - t0, 1), points=rows)
    (run_dir / "match3d.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    write_index(run_dir)
    return res


def write_index(run_dir) -> Path:
    """``points/index.json``: lista de puntos para el navegador de puntos del visor."""
    run_dir = Path(run_dir)
    rows = []
    for d in (run_dir / "points").iterdir():
        f = d / "row.json"
        if d.is_dir() and f.exists() and (d / "viewer" / "index.html").exists():
            r = json.loads(f.read_text())
            rows.append({k: r.get(k) for k in ("id", "status", "events", "px_median", "score_after", "winner")})
    rows.sort(key=lambda r: r["id"])
    out = run_dir / "points" / "index.json"
    out.write_text(json.dumps(dict(points=rows), ensure_ascii=False), encoding="utf-8")
    return out
