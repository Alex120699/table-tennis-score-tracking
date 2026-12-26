"""Análisis 3D de un partido del historial (proyecto ``tt3d``), lanzado desde la plataforma.

El 3D vive en otro entorno de Python (``tt3d/.venv``: PyTorch, pose…), así que aquí solo se prepara la
petición, se lanza ``tt3d pipeline`` como proceso aparte y se lee su avance de ``status.json``. El proceso
no depende del servidor: si este se cierra, el análisis sigue y al volver se ve por dónde va.

Carpeta de cada partido: ``data/runs3d/<id>/`` (``request.json``, ``status.json``, ``logs/``, ``points/``…).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import db
import rally_web
import score_tracker

log = logging.getLogger("analysis3d")

ROOT = Path(__file__).parent
TT3D = ROOT / "tt3d"
RUNS = db.DATA_DIR / "runs3d"
VIDEOS = ROOT / "videos"
STALE_S = 45.0  # el proceso escribe su estado cada 2 s: si lleva más que esto callado, ya no existe
N_TABLE_POINTS = 6  # 4 esquinas del tablero y los 2 extremos superiores de la red
MAX_TABLE_ERR = 15.0  # px a escala 4K (medios): por encima, la mesa marcada no encaja
# Los clics se guardan como fracción del ancho y del alto de la imagen: valen igual para el vídeo de 1080p donde
# se marcan que para el 4K con el que se calcula (son la misma imagen a otra resolución).

lock = threading.Lock()


def tt3d_python() -> Path:
    win = TT3D / ".venv" / "Scripts" / "python.exe"
    return win if win.exists() else TT3D / ".venv" / "bin" / "python"


def available() -> bool:
    return tt3d_python().exists()


def run_dir(match_id: int) -> Path:
    return RUNS / str(match_id)


def _read_status(match_id: int) -> dict[str, Any] | None:
    path = run_dir(match_id) / "status.json"
    for _ in range(3):  # se reescribe cada 2 s: un instante puede no estar
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, PermissionError):
            time.sleep(0.05)
    return None


def _write_status(match_id: int, **fields: Any) -> None:
    """Estado escrito por la plataforma (descarga del 4K, parada, error al lanzar)."""
    d = run_dir(match_id)
    d.mkdir(parents=True, exist_ok=True)
    st = {"state": "running", "step": None, "progress": 0.0, "message": "", "error": None, "pid": None,
          "started": time.time(), "steps": [], **fields, "updated": time.time()}
    write_atomic(d / "status.json", json.dumps(st, ensure_ascii=False))


def write_atomic(path: Path, text: str, tries: int = 40) -> None:
    """Escribe por un temporal y lo pone en su sitio. En Windows no se puede sustituir un fichero que otro tiene
    abierto (la ficha lee el estado cada 2 s): se reintenta un momento en vez de fallar. El temporal lleva el hilo
    y el proceso en el nombre para que dos escritores no se pisen."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for i in range(tries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if i == tries - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.025)


def status(match_id: int) -> dict[str, Any]:
    """Lo que necesita la ficha del partido: si está configurado, por dónde va y si hay resultados."""
    row = db.get_3d(match_id)
    st = _read_status(match_id) or {}
    state = st.get("state", "none")
    if state == "running" and time.time() - st.get("updated", 0) > STALE_S:
        state = "interrupted"
    d = run_dir(match_id)
    has_results = (d / "points" / "analisis.html").is_file()
    stale = False
    if has_results and row and row.get("events_hash"):
        match = db.get_match(match_id)
        stale = match is not None and db.events_hash(match["events"]) != row["events_hash"]
    return {
        "available": available(),
        "configured": bool(row and row.get("table_points")),
        "table_points": row.get("table_points") if row else None,
        "reference_t": row.get("reference_t") if row else None,
        "video_4k": row.get("video_4k") if row else None,
        "state": state, "step": st.get("step"), "progress": st.get("progress", 0.0),
        "message": st.get("message", ""), "error": st.get("error"), "steps": st.get("steps", []),
        "started": st.get("started"), "has_results": has_results, "stale": stale,
    }


def points(match_id: int) -> list[dict[str, Any]]:
    """Puntos reconstruidos en 3D: id, momento del vídeo, marcador tras el punto y fiabilidad.

    Con ``score_after`` (el marcador leído, izquierda/derecha) la ficha enlaza cada fila de su tabla con su punto."""
    d = run_dir(match_id)
    try:
        segmented = json.loads((d / "points.json").read_text(encoding="utf-8"))["points"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return []
    try:
        analysed = {p["id"]: p for p in json.loads((d / "analysis.json").read_text(encoding="utf-8"))["points"]}
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        analysed = {}
    out = []
    for p in segmented:
        if not (d / "points" / str(p["id"]) / "viewer" / "index.html").is_file():
            continue  # sin bola o con el ajuste fallido: no hay nada que ver
        a = analysed.get(p["id"], {})
        out.append({"id": p["id"], "t_start": p["t_start"], "t_end": p["t_end"], "score_after": p.get("score_after"),
                    "reliability": a.get("reliability"), "rally": a.get("rally")})
    return out


def any_running() -> int | None:
    """Id del partido cuyo 3D está en marcha (uno cada vez: comparten la GPU)."""
    if not RUNS.is_dir():
        return None
    for d in RUNS.iterdir():
        if d.name.isdigit():
            st = _read_status(int(d.name))
            if st and st.get("state") == "running" and time.time() - st.get("updated", 0) <= STALE_S:
                return int(d.name)
    return None


def download_4k(source: str, on_progress) -> str:
    """Descarga el vídeo a la máxima resolución (hasta 2160p), con audio (se usa para afinar el final del punto).

    Se prefiere VP9, que es lo que ha visto el detector de bola; si no lo hay, lo mejor disponible."""
    import yt_dlp

    VIDEOS.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": score_tracker.FORMAT_HIGH_RES.format(h=2160),
        "outtmpl": str(VIDEOS / "%(id)s_%(height)sp_3d.%(ext)s"),
        "merge_output_format": "mkv",
        "noplaylist": True, "quiet": True, "noprogress": True,
        "progress_hooks": [on_progress],
    }
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        path = Path(ydl.prepare_filename(info)).with_suffix(".mkv")
    if not path.is_file():
        raise FileNotFoundError(f"la descarga no dejó el fichero esperado: {path}")
    return str(path.resolve())


def check_table(points: list[list[float]]) -> dict[str, Any]:
    """Seis clics (fracciones de la imagen; 4 esquinas en cualquier orden y después los 2 postes de la red) →
    los mismos ordenados, el error de la cámara que sale de ellos (px a escala 4K) y la mesa proyectada."""
    if not available():
        raise RuntimeError("no está instalado el entorno del 3D (tt3d/.venv)")
    if len(points) != N_TABLE_POINTS or any(len(p) != 2 for p in points):
        raise ValueError("hacen falta 6 puntos: las 4 esquinas de la mesa y lo alto de los 2 postes de la red")
    W, H = 3840, 2160
    px = [[float(x) * W, float(y) * H] for x, y in points]
    res = subprocess.run([str(tt3d_python()), "-m", "tt3d.cli", "calib-check", "--size", str(W), str(H)],
                         input=json.dumps(px), capture_output=True, text=True, encoding="utf-8", cwd=str(TT3D),
                         env={**os.environ, "PYTHONIOENCODING": "utf-8"}, timeout=120)
    if res.returncode:
        raise RuntimeError(f"no se pudo comprobar la mesa: {res.stderr.strip()[-300:]}")
    out = json.loads(res.stdout.strip().splitlines()[-1])
    if "error" in out:
        raise ValueError(out["error"])

    def norm(pts):
        return [[round(x / W, 6), round(y / H, 6)] for x, y in pts]

    return {"points": norm(out["points"]), "outline": [norm(line) for line in out["outline"]],
            "mean_error_px": out["mean_error_px"], "max_error_px": out["max_error_px"],
            "per_point_error_px": out["per_point_error_px"], "ok": out["mean_error_px"] <= MAX_TABLE_ERR}


def save_table(match: Any, points: list[list[float]], reference_t: float | None) -> dict[str, Any]:
    """Comprueba y guarda la mesa marcada. Si ya había resultados con otra mesa, dejan de valer al relanzar."""
    res = check_table(points)
    if not res["ok"]:
        raise ValueError(f"la mesa marcada no encaja (error medio {res['mean_error_px']:.0f} px): revisa los puntos")
    db.save_3d(int(match["id"]), table_points=res["points"], reference_t=reference_t)
    return res


def frame_video(match: Any) -> str:
    """Vídeo del que sale el fotograma para marcar: el del 3D si ya está en disco (más nítido), o el del marcador."""
    row = db.get_3d(int(match["id"])) or {}
    v = row.get("video_4k")
    return v if v and Path(v).is_file() else match["video_path"]


def reuse_lift(match_id: int, image_points: list[list[float]]) -> int | None:
    """Si otro partido se calculó con exactamente la misma mesa en la imagen (misma cámara, sin moverse: los clics
    copiados de él) y el mismo tamaño de vídeo, su red primero 3D vale tal cual: se copia y se ahorra entrenarla
    (media hora). Devuelve el partido del que se copió, o None."""
    dst = run_dir(match_id) / "lift_v1.pt"
    if dst.is_file() or not RUNS.is_dir():
        return None
    for d in sorted(RUNS.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not d.name.isdigit() or int(d.name) == match_id or not (d / "lift_v1.pt").is_file():
            continue
        try:
            other = json.loads((d / "request.json").read_text(encoding="utf-8"))["image_points"]
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            continue
        if len(other) == len(image_points) and all(abs(a - b) < 0.05 for p, q in zip(other, image_points)
                                                   for a, b in zip(p, q)):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(d / "lift_v1.pt", dst)
            log.info("Partido %d: red 3D copiada del partido %s (misma cámara)", match_id, d.name)
            return int(d.name)
    return None


def start(match: Any, table_points: list[list[float]] | None = None, reference_t: float | None = None,
          video_4k: str | None = None, redo: list[str] | None = None) -> None:
    """Guarda la configuración (si viene) y lanza el análisis en segundo plano."""
    match_id = int(match["id"])
    if not available():
        raise RuntimeError("no está instalado el entorno del 3D (tt3d/.venv)")
    with lock:
        busy = any_running()
        if busy is not None:
            raise RuntimeError("ya hay un análisis 3D en marcha" + ("" if busy == match_id else f" (partido {busy})"))
        prev = db.get_3d(match_id) or {}
        if table_points:  # vienen sin comprobar: se ordenan y se valida que la mesa encaja
            res = check_table(table_points)
            if not res["ok"]:
                raise ValueError(f"la mesa marcada no encaja (error medio {res['mean_error_px']:.0f} px)")
            table_points = res["points"]
        table_points = table_points or prev.get("table_points")
        if not table_points or len(table_points) != N_TABLE_POINTS:
            raise ValueError("falta marcar la mesa (4 esquinas y los 2 postes de la red)")
        video_4k = video_4k or prev.get("video_4k")
        if video_4k and not Path(video_4k).is_file():
            raise FileNotFoundError(f"no existe el vídeo: {video_4k}")
        reference_t = reference_t if reference_t is not None else prev.get("reference_t")
        d = run_dir(match_id)
        used = {}
        if (d / "request.json").is_file():  # con qué mesa y qué vídeo se calculó lo que hay
            used = json.loads((d / "request.json").read_text(encoding="utf-8"))
        changed = bool(used) and (("table_points" in used and used["table_points"] != table_points)
                                  or (video_4k is not None and used.get("video") != video_4k))
        db.save_3d(match_id, table_points=table_points, reference_t=reference_t, video_4k=video_4k,
                   events_hash=db.events_hash(match["events"]))
        if changed and d.is_dir():  # otra mesa u otro vídeo: nada de lo calculado vale
            shutil.rmtree(d)
        _write_status(match_id, step="download" if not video_4k else "prepare", message="Preparando…")

    def worker() -> None:
        try:
            video = video_4k
            if not video:
                if not str(match["source"]).startswith(("http://", "https://")):
                    video = match["video_path"]  # vídeo local: es el que hay
                else:
                    last = [0.0]

                    def hook(p: dict[str, Any]) -> None:
                        # yt-dlp llama aquí muchas veces por segundo: basta con avisar cada segundo, y un fallo al
                        # escribir el estado no debe cortar la descarga (yt-dlp la abortaría).
                        if p.get("status") != "downloading" or time.time() - last[0] < 1.0:
                            return
                        last[0] = time.time()
                        total = p.get("total_bytes") or p.get("total_bytes_estimate") or 0
                        pct = p.get("downloaded_bytes", 0) / total if total else 0.0
                        try:
                            _write_status(match_id, step="download", message=f"Descargando el vídeo en 4K… {pct:.0%}")
                        except OSError:
                            log.warning("No se pudo escribir el estado de la descarga del partido %d", match_id)
                    video = download_4k(match["source"], hook)
                db.save_3d(match_id, video_4k=video)
            fps, width, height = _video_info(video)
            preview = match["video_path"] if match["video_path"] != video else None
            if not preview and height > 1080 and str(match["source"]).startswith(("http://", "https://")):
                # marcador leído en 4K: los jugadores y el visor siguen usando la versión ligera de 1080p
                _write_status(match_id, step="download", message="Descargando la versión de 1080p…")
                preview = score_tracker.resolve_video(match["source"], {"download": {"max_height": 1080}})[0]
            request = {
                "video": video, "preview_video": preview,
                "db_match": match_id, "table_points": table_points,
                "image_points": [[x * width, y * height] for x, y in table_points], "players": [match["player_a"], match["player_b"]],
                "reference_frame": int(round((reference_t or 0.0) * fps)),
            }
            d = run_dir(match_id)
            d.mkdir(parents=True, exist_ok=True)
            (d / "request.json").write_text(json.dumps(request, ensure_ascii=False, indent=1), encoding="utf-8")
            (d / "match.yaml").unlink(missing_ok=True)  # se rehace con la petición
            cuts = rally_web.cuts_of(match_id)  # cuándo empieza y acaba cada punto: el 3D busca la bola ahí dentro
            if cuts["source"] in ("red", "a mano"):
                (d / "cuts.json").write_text(json.dumps(cuts["cuts"]), encoding="utf-8")
            reuse_lift(match_id, request["image_points"])
            cmd = [str(tt3d_python()), "-m", "tt3d.cli", "pipeline", "--run", str(d), "--request", str(d / "request.json")]
            if redo:
                cmd += ["--redo", ",".join(redo)]
            _write_status(match_id, step="prepare", message="Arrancando…")
            how = _launch_detached(cmd, d / "pipeline.log")
            log.info("Análisis 3D del partido %d lanzado en %s (%s)", match_id, d, how)
        except Exception as exc:  # noqa: BLE001 - se muestra en la ficha
            log.exception("No se pudo lanzar el análisis 3D del partido %d", match_id)
            _write_status(match_id, state="error", error=str(exc))

    threading.Thread(target=worker, daemon=True).start()


def _launch_detached(cmd: list[str], log_path: Path) -> str:
    """Lanza el análisis de forma que sobreviva al servidor.

    En Windows, si el servidor corre dentro de un «job» (lo hace la app de escritorio que lo arranca), al cerrarlo
    mueren todos sus descendientes. Se pide el proceso a WMI, que lo crea como hijo suyo y fuera de todo job; si
    WMI falla, se intenta salir del job; si tampoco, se lanza normal."""
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    if sys.platform != "win32":
        with open(log_path, "a", encoding="utf-8") as out:
            subprocess.Popen(cmd, cwd=str(TT3D), stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        return "normal"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP
    line =f'cmd /c set PYTHONIOENCODING=utf-8&& {subprocess.list2cmdline(cmd)} >> "{log_path}" 2>&1'
    ps = ("$r = Invoke-CimMethod -ClassName Win32_Process -MethodName Create "
          "-Arguments @{CommandLine=$env:TT3D_CMD; CurrentDirectory=$env:TT3D_CWD}; [string]$r.ReturnValue")
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], capture_output=True,
                             text=True, timeout=60, env={**os.environ, "TT3D_CMD": line, "TT3D_CWD": str(TT3D)})
        if res.stdout.strip() == "0":
            return "WMI"
        log.warning("WMI no pudo lanzar el análisis: %s %s", res.stdout.strip(), res.stderr.strip()[-200:])
    except (OSError, subprocess.TimeoutExpired) as exc:
        log.warning("WMI no pudo lanzar el análisis: %s", exc)
    with open(log_path, "a", encoding="utf-8") as out:
        try:  # salirse del job (si hay varios anidados, solo del más interno: por eso WMI va primero)
            subprocess.Popen(cmd, cwd=str(TT3D), stdout=out, stderr=subprocess.STDOUT, env=env,
                             creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB)
            return "fuera del job"
        except OSError:
            pass
    with open(log_path, "a", encoding="utf-8") as out:  # dentro del job: muere si se cierra el servidor
        subprocess.Popen(cmd, cwd=str(TT3D), stdout=out, stderr=subprocess.STDOUT, env=env, creationflags=flags)
    return "dentro del job"


def _video_info(video: str) -> tuple[float, int, int]:
    import cv2

    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 60.0
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not size[0]:
        raise FileNotFoundError(f"no se puede abrir el vídeo: {video}")
    return float(fps), size[0], size[1]


def stop(match_id: int) -> bool:
    """Para el análisis en marcha (el proceso y los que haya lanzado). Lo hecho se conserva y se puede reanudar."""
    st = _read_status(match_id)
    if not st or st.get("state") != "running":
        return False
    pid = st.get("pid")
    if pid:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            subprocess.run(["pkill", "-TERM", "-P", str(pid)], capture_output=True)
            subprocess.run(["kill", "-TERM", str(pid)], capture_output=True)
    _write_status(match_id, **{**st, "state": "stopped", "message": "Detenido"})
    return True
