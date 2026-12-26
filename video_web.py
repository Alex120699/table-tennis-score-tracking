"""Pantalla «Vídeo» (``/video``): el partido final, solo los puntos y con marcador.

Se ve al momento, saltando de punto en punto sobre el vídeo original, y se exporta a un MP4 en
``data/highlights/<id>_<altura>.mp4``. Junto a él, un ``.info.json`` dice con qué cortes se montó,
para avisar si han cambiado desde entonces.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from flask import Blueprint, abort, jsonify, request, send_file, send_from_directory

import db
import highlights
import rally_web

LIGHT = rally_web.DATA / "light"  # copias ligeras sin HDR, para el móvil
HEIGHTS = (720, 1080, 2160)
log = logging.getLogger("video")
bp = Blueprint("video", __name__)
lock = threading.Lock()
stop = threading.Event()
job: dict = {"state": "idle", "match_id": None, "height": None, "done": 0, "total": 0, "error": ""}


@lru_cache(maxsize=64)
def source_of(match_id: int, video_path: str) -> tuple[Path, bool, int]:
    video, sound = highlights.best_video(match_id, video_path)
    return video, sound, highlights.video_height(video)


@lru_cache(maxsize=64)
def hdr_of(match_id: int, video_path: str) -> bool:
    return highlights.is_hlg(source_of(match_id, video_path)[0])


def recipe(match_id: int) -> dict:
    """Todo lo que decide cómo queda el vídeo."""
    row = db.get_match(match_id) or abort(404)
    try:
        cuts = highlights.cuts_from_rallies(match_id)
        if cuts is None:
            cuts = highlights.find_cuts(match_id)
    except SystemExit as exc:  # los avisos de highlights.py, pensados para la consola
        abort(409, str(exc))
    # la conversión de HDR forma parte del resultado: si se cambia, lo exportado antes queda antiguo
    look = {"tone": highlights.TONE} if hdr_of(match_id, row["video_path"]) else {}
    return look | {"cuts": [asdict(c) for c in cuts], "players": [row["player_a"], row["player_b"]],
            "title": highlights.short_title(row), "shirts": rally_web.shirts_of(match_id)}


def signature(rec: dict) -> str:
    return hashlib.sha1(json.dumps(rec, sort_keys=True).encode()).hexdigest()


def output(match_id: int, height: int) -> Path:
    return highlights.OUT_DIR / f"{match_id}_{height}.mp4"


def exports(match_id: int, sign: str) -> list[dict]:
    out = []
    for height in HEIGHTS:
        path = output(match_id, height)
        info = path.with_suffix(".info.json")
        if path.is_file():
            made = json.loads(info.read_text(encoding="utf-8")) if info.is_file() else {}
            out.append({"height": height, "size": path.stat().st_size, "made": path.stat().st_mtime,
                        "current": made.get("signature") == sign})
    return out


@bp.get("/video")
def page():
    return send_from_directory(rally_web.ROOT / "static", "video.html")


@bp.get("/api/video/<int:match_id>")
def match(match_id: int):
    rec = recipe(match_id)
    row = db.get_match(match_id)
    video, sound, height = source_of(match_id, row["video_path"])
    if not video.is_file():
        abort(409, "No se encuentra el vídeo original en el disco")
    return jsonify(rec | {"sound": sound, "height": height, "exports": exports(match_id, signature(rec)),
                          "light": (rally_web.DATA / "proxy" / f"{match_id}.mp4").is_file()})


@bp.get("/api/video/<int:match_id>/source")
def source(match_id: int):
    row = db.get_match(match_id) or abort(404)
    video = source_of(match_id, row["video_path"])[0]
    # el navegador no abre «matroska» por el nombre, pero VP9 en MKV y en WebM es lo mismo
    kind = "video/webm" if video.suffix == ".mkv" else "video/mp4"
    return send_file(video, mimetype=kind, conditional=True)


@bp.get("/api/video/<int:match_id>/light")
def light(match_id: int):
    path = LIGHT / f"{match_id}.mp4"
    return send_file(path if path.is_file() else rally_web.DATA / "proxy" / f"{match_id}.mp4", conditional=True)


@bp.get("/api/video/<int:match_id>/<int:height>.mp4")
def exported(match_id: int, height: int):
    row = db.get_match(match_id) or abort(404)
    path = output(match_id, height)
    if height not in HEIGHTS or not path.is_file():
        abort(404)
    name = re.sub(r'[<>:"/\\|?*]', "", f"{row['player_a']} vs {row['player_b']}")
    return send_file(path, mimetype="video/mp4", conditional=True, as_attachment="ver" not in request.args,
                     download_name=f"{name} ({'4K' if height == 2160 else f'{height}p'}).mp4")


@bp.get("/api/video/job")
def status():
    with lock:
        return jsonify(job)


@bp.post("/api/video/<int:match_id>/export")
def export(match_id: int):
    row = db.get_match(match_id) or abort(404)
    height = (request.get_json(silent=True) or {}).get("height")
    if height not in HEIGHTS or height > source_of(match_id, row["video_path"])[2]:
        abort(400, "Este partido no se puede exportar con esa calidad")
    rec = recipe(match_id)
    if not rec["cuts"]:
        abort(409, "Este partido no tiene puntos que montar")
    with lock:
        if job["state"] == "running":
            abort(409, "Ya se está montando otro vídeo: espera a que acabe")
        stop.clear()
        job.update(state="running", match_id=match_id, height=height, done=0, total=len(rec["cuts"]), error="")
    threading.Thread(target=work, args=(match_id, height, rec), daemon=True).start()
    return jsonify(ok=True)


@bp.post("/api/video/stop")
def cancel():
    stop.set()
    return jsonify(ok=True)


def work(match_id: int, height: int, rec: dict) -> None:
    path = output(match_id, height)
    part = path.with_suffix(".part.mp4")

    def progress(done: int) -> None:
        with lock:
            job["done"] = done

    state, error = "done", ""
    try:
        highlights.render(match_id, [highlights.Cut(**c) for c in rec["cuts"]], part, height, progress, stop)
        path.with_suffix(".info.json").unlink(missing_ok=True)  # si algo falla a medias, mejor «antiguo» que un dato falso
        part.replace(path)
        path.with_suffix(".info.json").write_text(json.dumps({"signature": signature(rec)}), encoding="utf-8")
        log.info("Vídeo del partido %s montado: %s", match_id, path.name)
    except highlights.Stopped:
        state = "stopped"
    except PermissionError:
        state, error = "error", "El vídeo anterior está abierto en otro sitio. Ciérralo y vuelve a exportar."
    except Exception as exc:  # noqa: BLE001 - se enseña en la pantalla
        log.exception("No se pudo montar el vídeo del partido %s", match_id)
        state, error = "error", f"No se pudo montar el vídeo: {exc}"
    finally:
        try:
            part.unlink(missing_ok=True)
        except OSError:
            pass
    with lock:
        job.update(state=state, error=error)
