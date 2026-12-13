"""Banco de pruebas: ejecuta las etapas actuales sobre una ventana de un vídeo largo y extrapola el tiempo y la
memoria al vídeo completo. Sirve para medir tiempos sin procesar horas de vídeo.

    tt3d bench PARTIDO.mp4 --start 9000 --frames 600 --out runs/bench_partido

La extrapolación es lineal en el número de fotogramas. Para ``register`` y ``ball_detect`` (que hoy cargan
en memoria todos los fotogramas de su rango) se extrapola también la memoria retenida.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import psutil

from .ball.detect import detect_candidates
from .ball.track import build_tracks
from .calib.register import register
from .config import BallDetectCfg, BallTrackCfg, PlayerCfg, PoseCfg, RegisterCfg
from .io.video import iter_frames, probe
from .pose.players import detection_counts, extract_poses
from .profiling import Profiler


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / 2**20


def run_bench(video, start: int, frames: int, out, log=print) -> dict:
    info = probe(video)
    N = info.frames
    stop = start + frames
    prof = Profiler()
    log(f"vídeo: {info.width}x{info.height} @ {info.fps:.2f} fps, {N} fotogramas ({N / info.fps / 60:.1f} min)")
    log(f"ventana: fotogramas {start}-{stop - 1} ({frames / info.fps:.1f} s)")

    # posicionarse al inicio de la ventana (coste fijo, no se extrapola)
    t = time.perf_counter()
    for _ in iter_frames(video, start, start + 1):
        pass
    seek_s = time.perf_counter() - t

    with prof.stage("decode", frames):
        for _ in iter_frames(video, start, stop):
            pass

    pose_cfg = PoseCfg(players={"izq": PlayerCfg(roi=(0.0, 0.05, 0.5, 1.0)),
                                "der": PlayerCfg(roi=(0.5, 0.05, 1.0, 1.0))}, debug_video=False)
    with prof.stage("pose", frames):
        poses = extract_poses(video, pose_cfg, None, log=lambda *a: None, start=start, stop=stop)

    rss0 = _rss_mb()
    with prof.stage("register", frames):
        register(video, poses["players"], start, info.width, info.height, RegisterCfg(), log=lambda *a: None,
                 start=start, stop=stop)
    reg_held = prof.timings[-1].rss_peak_mb - rss0

    bd = BallDetectCfg(frames=(start + 3, stop - 4))
    rss0 = _rss_mb()
    with prof.stage("ball_detect", frames):
        cands = detect_candidates(video, bd, log=lambda *a: None)
    det_held = prof.timings[-1].rss_peak_mb - rss0

    with prof.stage("ball_track", len(cands)):
        tracks = build_tracks(cands, poses["players"], info.width, info.height, BallTrackCfg(), log=lambda *a: None)

    scale = N / frames
    rows = []
    for tm in prof.timings:
        n = tm.frames or frames
        rows.append(dict(stage=tm.stage, window_s=round(tm.seconds, 2), fps=round(n / tm.seconds, 1),
                         full_video_min=round(tm.seconds * N / n / 60, 1)))
    mem = dict(register_held_mb_window=round(reg_held), register_held_gb_full=round(reg_held * scale / 1024, 1),
               ball_detect_held_mb_window=round(det_held), ball_detect_held_gb_full=round(det_held * scale / 1024, 1))
    res = dict(video=str(video), width=info.width, height=info.height, fps=info.fps, total_frames=N,
               window=[start, stop], seek_s=round(seek_s, 1), stages=rows, memory=mem,
               pose_detected=detection_counts(poses), mean_candidates=round(
                   sum(len(v) for v in cands.values()) / max(1, len(cands)), 1), tracks=len(tracks),
               timings=prof.as_list())
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    log(f"\n{'etapa':12s} {'ventana s':>9s} {'fps':>7s} {'vídeo completo':>15s}")
    for r in rows:
        log(f"{r['stage']:12s} {r['window_s']:9.1f} {r['fps']:7.1f} {r['full_video_min']:12.1f} min")
    log(f"memoria retenida — register: {mem['register_held_mb_window']} MB en la ventana → "
        f"~{mem['register_held_gb_full']} GB en el vídeo completo")
    log(f"memoria retenida — ball_detect: {mem['ball_detect_held_mb_window']} MB en la ventana → "
        f"~{mem['ball_detect_held_gb_full']} GB si el rango fuese el vídeo completo")
    log(f"candidatos a bola por fotograma: {res['mean_candidates']}, trayectorias: {len(tracks)}, "
        f"pose detectada: {res['pose_detected']}")
    return res
