"""Segmentación de un partido en puntos → ``points.json``.

Señales:
- **cruces de bola**: trayectorias de candidatos a bola (``activity.py`` + ``ball/track.py``) que recorren al menos
  ``min_span_px`` en horizontal sobre la mesa. Un punto es una racha de cruces separados menos de ``max_gap_s``.
- **marcador** (si hay): cada cambio cierra un punto y dice quién lo ganó. Fija cuántos puntos hay; el punto k
  es la última racha de cruces antes de que se vea el marcador k.
- **audio** (si hay): el último transitorio fuerte poco después del último cruce afina el final del punto.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from ..ball.track import build_tracks
from ..config import BallTrackCfg, CalibCfg
from . import audio as audio_mod
from .activity import ActivityCfg, ball_activity
from .score import PointEnd, find_match, from_csv, from_db, point_ends


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ZoneCfg(_M):
    zone: tuple[int, int, int, int]  # recorte (x, y, w, h) en la imagen de trabajo (1080p)
    polygon: list[tuple[float, float]]  # mesa + aire por encima
    exclude: list[tuple[int, int, int, int]] = []  # marcador y árbitro, etc.
    scale: int = 2  # resolución de trabajo = original / scale


class ScoreSrcCfg(_M):
    db_match: int | None = None  # id en data/matches.db de la app del marcador
    csv: str | None = None  # CSV de score_tracker.py
    auto: bool = True  # buscar el partido en la base de datos por el nombre del vídeo


class SegCfg(_M):
    min_span_px: float = 120.0
    max_gap_s: float = 2.5
    min_crossings: int = 2  # sin marcador: rachas con menos cruces se descartan
    pre_s: float = 0.8  # el saque (lanzamiento) empieza antes del primer cruce
    post_s: float = 0.5
    score_lag_s: float = 0.5  # el marcador se gira al menos esto después del final del punto
    audio_k: float = 8.0  # umbral (múltiplos del MAD) de los transitorios de audio para afinar el final
    audio_window_s: float = 1.0


class MatchCfg(_M):
    video: str
    zone: ZoneCfg
    score: ScoreSrcCfg = ScoreSrcCfg()
    segment: SegCfg = SegCfg()
    track: BallTrackCfg = BallTrackCfg(v_min=2, v_max=130, seed_max_acc=5, radius0=8, radius_k=0.25, min_len=6)
    use_audio: bool = True
    calibration: CalibCfg | None = None  # 5–6 clics (``tt3d calib-click``), en píxeles del vídeo original
    preview_video: str | None = None  # versión ligera/SDR del mismo vídeo para los recortes del visor
    ball_model: str | None = None  # red entrenada (paso 3); sin ella, la heurística de ``activity.py``
    ball_thr: float = 0.3
    lift_model: str | None = None  # red primero 3D (``tt3d lift-train``): sus eventos guían el ajuste 3D
    floor_y: float | None = None  # suelo efectivo para los jugadores; None = se estima con los golpes (players3d)
    players: list[str] | None = None  # nombres opcionales: el primero, el de la izquierda de la imagen en el primer punto


def load_match_config(path) -> MatchCfg:
    return MatchCfg.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))


@dataclass
class Point:
    id: int
    f_start: int
    f_end: int
    t_start: float
    t_end: float
    crossings: int
    winner: str | None = None  # "izq" | "der" (lado del marcador antes del punto)
    score_before: list[int] | None = None
    score_after: list[int] | None = None
    game_end: bool = False
    flags: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------------------------------------
def crossings(tracks: list[dict], min_span_px: float) -> list[tuple[int, int]]:
    out = []
    for t in tracks:
        xs = [v[0] for v in t.values()]
        if max(xs) - min(xs) >= min_span_px:
            out.append((min(t), max(t)))
    return sorted(out)


def _clusters(cross: list[tuple[int, int]], gap_f: float) -> list[list[tuple[int, int]]]:
    out: list[list[tuple[int, int]]] = []
    for c in cross:
        if out and c[0] - max(e for _, e in out[-1]) <= gap_f:
            out[-1].append(c)
        else:
            out.append([c])
    return out


def _refine_end(f_end: int, onsets, fps: float, cfg: SegCfg) -> int:
    if onsets is None:
        return f_end
    t = f_end / fps
    sel = (onsets.times > t) & (onsets.times <= t + cfg.audio_window_s) & (onsets.strength >= cfg.audio_k)
    return int(round(onsets.times[sel][-1] * fps)) if sel.any() else f_end


def segment_points(cross: list[tuple[int, int]], fps: float, n_frames: int, cfg: SegCfg,
                   ends: list[PointEnd] | None = None, onsets=None) -> list[Point]:
    gap_f = cfg.max_gap_s * fps
    pre, post = int(cfg.pre_s * fps), int(cfg.post_s * fps)
    points: list[Point] = []

    def make(cl, pid, **kw):
        f0 = max(0, cl[0][0] - pre)
        f1 = min(n_frames - 1, _refine_end(max(e for _, e in cl), onsets, fps, cfg) + post)
        return Point(pid, f0, f1, round(f0 / fps, 2), round(f1 / fps, 2), len(cl), **kw)

    if not ends:
        for cl in _clusters(cross, gap_f):
            if len(cl) >= cfg.min_crossings:
                points.append(make(cl, len(points)))
        return points

    prev_t = 0.0
    for k, e in enumerate(ends):
        lo, hi = prev_t * fps, (e.t - cfg.score_lag_s) * fps
        win = [c for c in cross if c[0] >= lo and c[1] <= hi]
        info = dict(winner=e.winner, score_before=list(e.before), score_after=list(e.after), game_end=e.game_end)
        cls = _clusters(win, gap_f)
        if not cls:
            p = Point(k, int(lo), int(hi), round(lo / fps, 2), round(hi / fps, 2), 0, flags=["sin_cruces"], **info)
        else:
            # la racha del punto: la última con suficientes cruces (las posteriores sueltas suelen ser la bola
            # devuelta al que saca); si ninguna llega al mínimo, la más larga
            good = [c for c in cls if len(c) >= cfg.min_crossings]
            cl = good[-1] if good else max(cls, key=len)
            p = make(cl, k, **info)
            if not good:
                p.flags.append("pocos_cruces")
        points.append(p)
        prev_t = e.t
    return points


# ---------------------------------------------------------------------------------------------------------
def _heuristic_candidates(cfg: MatchCfg, acfg: ActivityCfg, out_dir: Path, backend: str, log):
    cache = out_dir / "activity.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        return d["frames"], d["candidates"]
    fr, _, pts = ball_activity(cfg.video, acfg, backend=backend,
                               progress=lambda n, N: log(f"  actividad: {n}/{N} fotogramas"))
    frames = fr.tolist()
    pts = [[[round(x, 1), round(y, 1)] for x, y in p] for p in pts]
    cache.write_text(json.dumps(dict(frames=frames, candidates=pts)))
    return frames, pts


def _model_candidates(cfg: MatchCfg, out_dir: Path, log):
    """Detecciones de la red (caché por modelo en ``detections_<modelo>.json``) con score ≥ ``ball_thr``."""
    cache = out_dir / f"detections_{Path(cfg.ball_model).stem}.json"
    if cache.exists():
        det = {int(f): v for f, v in json.loads(cache.read_text())["detections"].items()}
    else:
        from ..ball.infer import detect_video
        det, st = detect_video(cfg.video, cfg.ball_model, cfg.zone.zone, cfg.zone.scale, thr=0.1,
                               progress=lambda n, N: log(f"  detector: {n}/{N} fotogramas"))
        cache.write_text(json.dumps(dict(model=cfg.ball_model, zone=list(cfg.zone.zone), stats=st, detections=det)))
        log(f"  detector: {st}")
    frames = sorted(det)
    return frames, [[p[:2] for p in det[f] if p[2] >= cfg.ball_thr] for f in frames]


def run_segmentation(cfg: MatchCfg, out_dir: str | Path, backend: str = "auto", log=print) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings = {}
    z = cfg.zone
    acfg = ActivityCfg(zone=z.zone, polygon=z.polygon, exclude=z.exclude, scale=z.scale)

    t0 = time.time()
    if cfg.ball_model:
        frames, pts = _model_candidates(cfg, out_dir, log)
        timings["detector_s"] = round(time.time() - t0, 1)
    else:
        frames, pts = _heuristic_candidates(cfg, acfg, out_dir, backend, log)
        timings["activity_s"] = round(time.time() - t0, 1)

    t0 = time.time()
    C = {int(f): p for f, p in zip(frames, pts)}
    tracks = build_tracks(C, {}, 1920, 1080, cfg.track, log=lambda *a: None)
    cross = crossings(tracks, cfg.segment.min_span_px)
    timings["tracks_s"] = round(time.time() - t0, 1)

    from ..io.stream import stream_info
    info = stream_info(cfg.video)

    t0 = time.time()
    ons = None
    if cfg.use_audio:
        ons = audio_mod.onsets(cfg.video)
    timings["audio_s"] = round(time.time() - t0, 1)

    ends, odd, src = None, [], None
    s = cfg.score
    mid = s.db_match if s.db_match is not None else (find_match(Path(cfg.video).stem) if s.auto else None)
    if s.csv:
        ends, odd = point_ends(from_csv(s.csv))
        src = f"csv:{s.csv}"
    elif mid is not None:
        ends, odd = point_ends(from_db(mid))
        src = f"db:{mid}"

    points = segment_points(cross, info.fps, info.frames, cfg.segment, ends, ons)
    res = dict(video=cfg.video, fps=info.fps, frames=info.frames, score_source=src,
               odd_score_changes=[asdict(o) if hasattr(o, "__dataclass_fields__") else o for o in odd],
               n_crossings=len(cross), timings=timings, points=[asdict(p) for p in points])
    (out_dir / "points.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    log(f"  {len(points)} puntos ({src or 'sin marcador'}); {len(cross)} cruces de bola; tiempos {timings}")
    return res
