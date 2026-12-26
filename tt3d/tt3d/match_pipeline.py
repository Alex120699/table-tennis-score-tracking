"""Un partido de punta a punta, en un solo comando reanudable (lo que lanza la plataforma del marcador).

    preparar → bola (segment) + red primero 3D (en paralelo) → 3D de cada punto → jugadores → análisis

Cada paso es un subproceso de ``tt3d.cli`` con su propio log en ``RUN/logs``; lo ya hecho se salta. El avance se
escribe en ``RUN/status.json`` (lo lee la plataforma, que corre en otro entorno de Python):

    {state: running|done|error, step, progress (0–1), message, pid, started, updated,
     steps: [{name, label, state: pending|running|done|skipped|error, progress, seconds}]}

La entrada es una configuración de partido normal (``match.yaml``) o una petición mínima (``request.json``) con el
vídeo y los 6 clics de la mesa; con la petición, la zona de la bola y lo demás se calculan aquí.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import yaml

from .config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L, TABLE_HALF_W, TABLE_Y

TT3D_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BALL_MODEL = TT3D_ROOT / "models" / "ballnet.pt"
UNIVERSAL_LIFT = TT3D_ROOT / "runs" / "universal" / "lift.pt"  # vale para cualquier cámara; sin ella, una por partido
LIFT_EPOCHS, LIFT_RALLIES = 12, 100000
MAX_CALIB_ERR = 15.0  # px (medios): por encima, los clics de la mesa están mal

# Orden de los clics de la mesa: 4 esquinas del tablero y los 2 extremos superiores de la red.
WORLD_POINTS = [[-TABLE_HALF_W, TABLE_Y, TABLE_HALF_L], [TABLE_HALF_W, TABLE_Y, TABLE_HALF_L],
                [TABLE_HALF_W, TABLE_Y, -TABLE_HALF_L], [-TABLE_HALF_W, TABLE_Y, -TABLE_HALF_L],
                [-NET_POST_X, NET_TOP_Y, 0.0], [NET_POST_X, NET_TOP_Y, 0.0]]

# (nombre, etiqueta para la página, peso en el avance total)
STEPS = [("prepare", "Preparar", 0.01), ("ball", "Bola y red 3D", 0.42), ("match3d", "Trayectorias 3D", 0.07),
         ("players", "Jugadores", 0.48), ("analyze", "Análisis", 0.02)]


def build_config(req: dict, run: Path) -> dict:
    """``request.json`` → diccionario de ``match.yaml`` (zona y polígono salen de la calibración)."""
    from .calib.table import auto_zone, calibrate
    from .config import CalibCfg
    from .io.stream import stream_info

    info = stream_info(req["video"])
    img = req["image_points"]
    if len(img) != len(WORLD_POINTS):
        raise ValueError(f"hacen falta {len(WORLD_POINTS)} puntos de la mesa (4 esquinas y 2 postes de la red)")
    calib = dict(image_points=img, world_points=WORLD_POINTS)
    if req.get("reference_frame") is not None:
        calib["reference_frame"] = int(req["reference_frame"])
    cam, ci = calibrate(CalibCfg(**calib), info.width, info.height)
    if ci["mean_error_px"] > MAX_CALIB_ERR * info.width / 3840:
        raise ValueError(f"la mesa marcada no encaja (error medio {ci['mean_error_px']:.0f} px): revisa los puntos")
    scale = 2 if info.width > 2600 else 1
    zone = auto_zone(cam, info.width, info.height, scale)
    xs, zs = (-TABLE_HALF_W, TABLE_HALF_W), (-TABLE_HALF_L, TABLE_HALF_L)
    import cv2
    P = cam.project([(x, y, z) for x in xs for z in zs for y in (TABLE_Y, TABLE_Y + 0.45)]) / scale
    hull = cv2.convexHull(P.astype(np.float32))[:, 0]
    cfg = dict(video=req["video"], zone=dict(scale=scale, zone=list(zone), polygon=np.round(hull).tolist()),
               calibration=calib, ball_model=req.get("ball_model") or str(DEFAULT_BALL_MODEL),
               lift_model=str(UNIVERSAL_LIFT if UNIVERSAL_LIFT.is_file() else run / "lift_v1.pt"))
    if req.get("preview_video"):
        cfg["preview_video"] = req["preview_video"]
    if req.get("db_match") is not None:
        cfg["score"] = dict(db_match=int(req["db_match"]))
    if req.get("players"):
        cfg["players"] = list(req["players"])
    return cfg


class Pipeline:
    def __init__(self, run, config=None, request=None, redo=()):
        self.run = Path(run).resolve()
        self.logs = self.run / "logs"
        self.logs.mkdir(parents=True, exist_ok=True)
        self.cfg_path = self.run / "match.yaml"
        self.config, self.request, self.redo = config, request, set(redo)
        self.t0 = time.time()
        self.steps = [dict(name=n, label=lab, state="pending", progress=0.0, seconds=0.0) for n, lab, _ in STEPS]
        self.message = ""

    # ------------------------------------------------------------------ estado
    def write(self, state="running", error=None):
        w = {n: wt for n, _, wt in STEPS}
        prog = sum(w[s["name"]] * (1.0 if s["state"] in ("done", "skipped") else s["progress"]) for s in self.steps)
        cur = next((s["name"] for s in self.steps if s["state"] == "running"), None)
        st = dict(state=state, step=cur, progress=round(prog, 4), message=self.message, error=error, pid=os.getpid(),
                  started=self.t0, updated=time.time(), steps=self.steps)
        tmp = self.run / f"status.json.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
        for i in range(40):  # en Windows falla si la plataforma lo está leyendo justo ahora: se reintenta
            try:
                os.replace(tmp, self.run / "status.json")
                return
            except PermissionError:
                if i == 39:
                    return  # el estado es informativo: mejor perder una actualización que tumbar el análisis
                time.sleep(0.025)

    def step(self, name):
        return next(s for s in self.steps if s["name"] == name)

    # ------------------------------------------------------------------ subprocesos
    def spawn(self, log_name, *args):
        f = open(self.logs / f"{log_name}.log", "w", encoding="utf-8", errors="replace")
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
        return subprocess.Popen([sys.executable, "-m", "tt3d.cli", *args], stdout=f, stderr=subprocess.STDOUT,
                                cwd=str(TT3D_ROOT), env=env), f

    def last(self, log_name, pattern):
        """Último acierto de ``pattern`` en el final del log (o None)."""
        p = self.logs / f"{log_name}.log"
        if not p.exists():
            return None
        with open(p, "rb") as f:
            f.seek(max(0, p.stat().st_size - 4000))
            m = re.findall(pattern, f.read().decode("utf-8", "replace"))
        return m[-1] if m else None

    def wait(self, name, procs, progress):
        """Espera a los subprocesos actualizando el avance; lanza si alguno falla."""
        s = self.step(name)
        t0 = time.time()
        while True:
            alive = [p for p, _ in procs if p.poll() is None]
            try:
                s["progress"] = float(np.clip(progress(), 0.0, 1.0))
            except Exception:  # noqa: BLE001  el avance es informativo
                pass
            s["seconds"] = round(time.time() - t0, 1)
            self.write()
            if not alive:
                break
            if any(p.poll() for p, _ in procs):  # uno ha fallado: se avisa ya en vez de esperar al resto (media hora)
                for p in alive:
                    p.kill()
                    p.wait()
                break
            time.sleep(2.0)
        for p, f in procs:
            f.close()
        bad = [p for p, _ in procs if p.returncode]
        if bad:
            raise RuntimeError(f"el paso «{s['label']}» falló (mira logs/ en {self.run})")

    # ------------------------------------------------------------------ pasos
    def do_prepare(self):
        if self.config and Path(self.config).resolve() != self.cfg_path:
            cfg = yaml.safe_load(Path(self.config).read_text(encoding="utf-8"))
            cfg.setdefault("lift_model", str(self.run / "lift_v1.pt"))
            self.cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        elif self.request:
            req = json.loads(Path(self.request).read_text(encoding="utf-8"))
            cfg = build_config(req, self.run)
            self.cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        elif not self.cfg_path.exists():
            raise FileNotFoundError("hace falta una configuración de partido o una petición (request.json)")
        from .segment.points import load_match_config
        self.cfg = load_match_config(self.cfg_path)  # valida
        if not self.cfg.calibration:
            raise ValueError("la configuración no tiene la calibración de la mesa")

    def do_ball(self):
        c, r = str(self.cfg_path), str(self.run)
        procs, has_seg, has_lift = [], False, False
        if not ((self.run / "points.json").exists() and list(self.run.glob("detections*.json"))):
            procs.append(self.spawn("segment", "segment", c, "--out", r))
            has_seg = True
        lift = Path(self.cfg.lift_model) if self.cfg.lift_model else None
        if lift and not lift.exists():
            synth = str(self.run / "lift_synth.npz")
            code = ("import sys; from tt3d.cli import main; "
                    f"main(['lift-data', {c!r}, '--out', {synth!r}, '--n', '{LIFT_RALLIES}']); "
                    f"main(['lift-train', {synth!r}, '--match-config', {c!r}, '--model', {str(lift)!r}, "
                    f"'--epochs', '{LIFT_EPOCHS}'])")
            f = open(self.logs / "lift.log", "w", encoding="utf-8", errors="replace")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
            procs.append((subprocess.Popen([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT,
                                           cwd=str(TT3D_ROOT), env=env), f))
            has_lift = True
        if not procs:
            return False

        def progress():
            parts = []
            if has_seg:
                m = self.last("segment", r"detector: (\d+)/(\d+)")
                done = (self.run / "points.json").exists()
                parts.append(1.0 if done else (int(m[0]) / int(m[1]) * 0.98 if m else 0.0))
            if has_lift:
                m = self.last("lift", r"época (\d+)")
                parts.append(1.0 if lift.exists() else 0.1 + 0.9 * int(m) / LIFT_EPOCHS if m else 0.03)
            self.message = " · ".join(f"{lab} {100 * v:.0f} %" for lab, v in zip(
                (["bola"] if has_seg else []) + (["red 3D"] if has_lift else []), parts))
            return min(parts)

        self.wait("ball", procs, progress)
        return True

    def _points(self):
        return json.loads((self.run / "points.json").read_text(encoding="utf-8"))["points"]

    def do_match3d(self):
        if (self.run / "match3d.json").exists():
            return False
        n = max(1, len(self._points()))

        def progress():
            k = len(list((self.run / "points").glob("*/row.json")))
            self.message = f"punto {k} de {n}"
            return k / n

        self.wait("match3d", [self.spawn("match3d", "match3d", str(self.cfg_path), "--run", str(self.run))], progress)
        return True

    def do_players(self):
        if (self.run / "players.json").exists():
            return False
        def progress():  # lo lento es la pose en la GPU; las poses ya calculadas (players.npz) se reutilizan
            p = self.logs / "players.log"
            txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
            m = re.search(r"personas y pose en la GPU: (\d+) puntos", txt)
            if not m:
                self.message = "cargando modelos"
                return 0.02
            n, k = int(m.group(1)), len(re.findall(r"punto \d+: \d+ candidatos", txt))
            self.message = f"pose: punto {k} de {n}" if k < n else "colocando a los jugadores"
            return 0.02 + 0.9 * (k / n if n else 1.0)

        self.wait("players", [self.spawn("players", "match-players", str(self.cfg_path), "--run", str(self.run))],
                  progress)
        return True

    def do_analyze(self):
        self.wait("analyze", [self.spawn("analyze", "analyze", str(self.run))], lambda: 0.5)
        return True

    # ------------------------------------------------------------------
    def clear(self, name):
        """Borra lo que marca un paso como hecho, para repetirlo (``--redo``)."""
        gl = {"ball": ["points.json", "detections*.json"], "match3d": ["match3d.json", "points/*/row.json"],
              "players": ["players.json"]}.get(name, [])
        for g in gl:
            for p in self.run.glob(g):
                p.unlink()

    def execute(self):
        try:
            for name, _, _ in STEPS:
                s = self.step(name)
                s["state"] = "running"
                self.message = ""
                self.write()
                t0 = time.time()
                if name in self.redo:
                    self.clear(name)
                ran = getattr(self, f"do_{name}")()
                s.update(state="done" if ran is not False else "skipped", progress=1.0)
                if ran is not False:
                    s["seconds"] = round(time.time() - t0, 1)
            self.message = ""
            self.write("done")
            return 0
        except BaseException as e:  # noqa: BLE001  el fallo se deja escrito para la plataforma
            for s in self.steps:
                if s["state"] == "running":
                    s["state"] = "error"
            self.write("error", error=str(e)[:500] or type(e).__name__)
            if isinstance(e, KeyboardInterrupt):
                return 130
            print(f"error: {e}", file=sys.stderr)
            return 1


def run_pipeline(run, config=None, request=None, redo=()) -> int:
    return Pipeline(run, config, request, redo).execute()
