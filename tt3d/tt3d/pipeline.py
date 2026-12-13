"""Orquestación por etapas con caché en disco: cada etapa escribe sus ficheros en la carpeta de salida y
no se recalcula si ya existen (salvo ``force``).

Estructura de ``out/``::

    ref.png                      fotograma de referencia
    calib/cam.json  calib/overlay.jpg  calib/info.json
    pose/poses.json pose/debug.mp4
    register/H.json register/info.json
    ball/cands.json ball/tracks.json ball/tracks.jpg
    scene/scene.json scene/fit.jpg
    results.json                 métricas (SPEC §3) para los tests de regresión
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import cv2

from .config import Config

STAGES = ["ref", "calib", "pose", "register", "ball_detect", "ball_track", "reconstruct"]


class Pipeline:
    def __init__(self, video, cfg: Config, out, force: set[str] | None = None, log=print):
        from .io.video import probe

        self.video, self.cfg, self.out = Path(video), cfg, Path(out)
        self.force = force or set()
        self._done: set[str] = set()
        self._hits: set[str] = set()  # etapas servidas desde la caché en esta ejecución
        self.log = log
        self.info = probe(self.video)
        self.out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ utilidades
    def p(self, rel: str) -> Path:
        q = self.out / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        return q

    def _cached(self, stage: str, *files: str) -> bool:
        """True si la etapa ya está en disco. Forzar una etapa la recalcula una sola vez por ejecución."""
        if stage in self._done:
            return True
        forced = stage in self.force or "all" in self.force
        ok = not forced and all(self.p(f).exists() for f in files)
        self.log(f"[{stage}] " + ("en caché" if ok else "calculando…"))
        if ok:
            self._hits.add(stage)
        self._done.add(stage)  # se marca antes de calcular: si falla, la excepción aborta la ejecución
        return ok

    @staticmethod
    def _dump(obj, path: Path):
        path.write_text(json.dumps(obj, separators=(",", ":")))

    @staticmethod
    def _load(path: Path):
        return json.loads(path.read_text())

    # ------------------------------------------------------------------ etapas
    def ref(self):
        if not self._cached("ref", "ref.png"):
            from .io.video import read_frame
            cv2.imwrite(str(self.p("ref.png")), read_frame(self.video, self.cfg.calibration.reference_frame))
        return cv2.imread(str(self.p("ref.png")))

    def calib(self):
        from .calib.table import calibrate, draw_overlay, reprojection_info
        from .geometry import Camera

        cc = self.cfg.calibration
        if not self._cached("calib", "calib/cam.json", "calib/info.json"):
            if cc.camera_file:
                cam = Camera.load(cc.camera_file)
                info = reprojection_info(cam, cc) | dict(source=cc.camera_file)
            else:
                cam, info = calibrate(cc, self.info.width, self.info.height)
                info["source"] = "solvePnP + barrido de focal"
            self.p("calib/cam.json").write_text(json.dumps(cam.to_dict()))
            self.p("calib/info.json").write_text(json.dumps(info, indent=1))
            cv2.imwrite(str(self.p("calib/overlay.jpg")), draw_overlay(self.ref(), cam, cc))
        return Camera.load(self.p("calib/cam.json")), self._load(self.p("calib/info.json"))

    def pose(self):
        from .pose.players import extract_poses

        if not self._cached("pose", "pose/poses.json"):
            t = time.time()
            poses = extract_poses(self.video, self.cfg.pose, self.p("pose/debug.mp4"), log=self.log)
            self._dump(poses, self.p("pose/poses.json"))
            self.log(f"  pose: {time.time() - t:.0f} s")
        return self._load(self.p("pose/poses.json"))

    def register(self, poses):
        from .calib.register import register, stability

        if not self._cached("register", "register/H.json", "register/info.json"):
            w, h = self.info.width, self.info.height
            Hs = register(self.video, poses["players"], self.cfg.calibration.reference_frame, w, h,
                          self.cfg.registration, log=self.log)
            self._dump(Hs, self.p("register/H.json"))
            self.p("register/info.json").write_text(json.dumps(stability(Hs, w, h), indent=1))
        return self._load(self.p("register/info.json"))

    def ball_detect(self):
        from .ball.detect import detect_candidates

        if not self._cached("ball_detect", "ball/cands.json"):
            self._dump(detect_candidates(self.video, self.cfg.ball_detect, log=self.log), self.p("ball/cands.json"))
        return self._load(self.p("ball/cands.json"))

    def ball_track(self, cands, poses):
        from .ball.track import build_tracks
        from .debug import draw_candidates

        if not self._cached("ball_track", "ball/tracks.json"):
            tracks = build_tracks(cands, poses["players"], self.info.width, self.info.height, self.cfg.ball_track,
                                  log=self.log)
            self._dump(tracks, self.p("ball/tracks.json"))
            cv2.imwrite(str(self.p("ball/tracks.jpg")), draw_candidates(self.ref(), cands, tracks))
        return self._load(self.p("ball/tracks.json"))

    def reconstruct(self, cam, poses, tracks):
        """Barata (segundos): se recalcula siempre."""
        from .ball.physics import Physics
        from .ball.reconstruct import reconstruct
        from .debug import crop_like_prototype, draw_ball_fit
        from .pose.placement import bat, place_players
        from .scene.export import build_scene, camera_view, write_scene

        self.log("[reconstruct] calculando…")
        cfg = self.cfg
        players = place_players(poses, cam, self.info.width, self.info.height, cfg.placement, log=self.log)
        phys = Physics(cfg.physics, poses["fps"])
        res = reconstruct(cam, phys, tracks, players, lambda n, k: bat(players, n, k, cfg.placement.bat_offset),
                          cfg.point, poses["n"], cfg.ball_track.min_len)
        scene = build_scene(poses["fps"], poses["n"], players, res.ball, res.events, res.bounces,
                            camera_view(cam, self.info.height))
        write_scene(scene, self.p("scene/scene.json"))
        cv2.imwrite(str(self.p("scene/fit.jpg")), crop_like_prototype(draw_ball_fit(self.ref(), cam, res.ball, res.obs)))
        return scene, res

    # ------------------------------------------------------------------ todo
    def run(self) -> dict:
        from .pose.players import detection_counts
        from .report.summary import ball_checks, format_report

        from .profiling import Profiler

        prof = Profiler()
        nv = self.info.frames
        f0, f1 = self.cfg.ball_detect.frames
        nb = f1 - f0 + 1

        def step(name, fn, frames=None):
            with prof.stage(name, frames) as t:
                out = fn()
                t.cached = name in self._hits
            return out

        step("ref", self.ref)
        cam, cinfo = step("calib", self.calib)
        poses = step("pose", self.pose, nv)
        reg = step("register", lambda: self.register(poses), nv)
        cands = step("ball_detect", self.ball_detect, nb)
        tracks = step("ball_track", lambda: self.ball_track(cands, poses), nb)
        scene, res = step("reconstruct", lambda: self.reconstruct(cam, poses, tracks))
        results = dict(
            timings=prof.as_list(),
            video=str(self.video),
            calibration=cinfo,
            registration=reg,
            pose=dict(frames=poses["n"], detected=detection_counts(poses)),
            tracks=[[min(map(int, t)), max(map(int, t)), len(t)] for t in tracks],
            segments=[dict(name=s.name, f0=s.f0, f1=s.f1, n_obs=s.n_obs, median_px=s.median_px, max_px=s.max_px,
                           info=s.info) for s in res.segments],
            events=res.events,
            ball_checks=ball_checks(scene),
        )
        self.p("results.json").write_text(json.dumps(results, indent=1, ensure_ascii=False))
        self.log("\n" + format_report(results))
        self.log("\n" + prof.table())
        return results


def prepare_viewer(run_dir, video, viewer_src, dest, preview=True, log=print) -> Path:
    """Carpeta servible del visor: index.html + poses.json (= scene.json) + punto.mp4."""
    from .io.video import make_preview

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(viewer_src) / "index.html", dest / "index.html")
    shutil.copy(Path(run_dir) / "scene" / "scene.json", dest / "poses.json")
    mp4 = dest / "punto.mp4"
    if preview and not mp4.exists():
        log("  transcodificando vídeo ligero para el visor…")
        make_preview(video, mp4)
    return dest
