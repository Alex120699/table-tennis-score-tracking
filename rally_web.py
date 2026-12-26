"""Pantalla «Puntos y sonido» (``/puntos``): el vídeo con su sonido dibujado debajo y los cortes para corregirlos.

Los cortes corregidos se guardan en ``data/rally/cuts/<id>.json``; con ellos se entrena ``rally.py``.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from flask import Blueprint, abort, jsonify, request, send_from_directory

import db

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "rally"
bp = Blueprint("rally", __name__)


def cuts_of(match_id: int) -> dict:
    """Lo corregido a mano; si no hay, lo que propone la red; si no, los cortes del vídeo resumen."""
    path, pred = DATA / "cuts" / f"{match_id}.json", DATA / "pred" / f"{match_id}.json"
    if path.is_file():
        saved = json.loads(path.read_text(encoding="utf-8"))
        done = saved["reviewed_to"]
        version = int(pred.stat().st_mtime) if pred.is_file() else 0
        if done > 0 and version and saved.get("pred_version", 0) != version:
            # la red se ha vuelto a entrenar: lo que falta por revisar se cambia por su propuesta nueva
            kept = [c for c in saved["cuts"] if c["start"] < done or c.get("touched")]
            kept += [{"start": c["start"], "end": c["end"], "doubt": c["source"] == "duda"}
                     for c in json.loads(pred.read_text(encoding="utf-8"))
                     if c["start"] >= done and not any(k["start"] < c["end"] and c["start"] < k["end"] for k in kept)]
            saved["cuts"] = sorted(kept, key=lambda c: c["start"])
            saved["pred_version"] = version
        return saved
    for source, path in (("red", DATA / "pred" / f"{match_id}.json"),
                         ("resumen", ROOT / "data" / "highlights" / f"{match_id}.json")):
        if path.is_file():
            cuts = json.loads(path.read_text(encoding="utf-8"))
            return {"source": source, "reviewed_to": 0, "pred_version": int(path.stat().st_mtime) if source == "red" else 0,
                    "cuts": [{"start": c["start"], "end": c["end"], "doubt": c["source"] in ("aprox", "duda")}
                             for c in cuts]}
    return {"source": "ninguno", "reviewed_to": 0, "cuts": []}


def shirts_of(match_id: int) -> list[str | None]:
    """Color de la camiseta de cada jugador (A, B); None si no se ha elegido."""
    path = DATA / "shirts" / f"{match_id}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else [None, None]


@bp.get("/puntos")
def page():
    return send_from_directory(ROOT / "static", "puntos.html")


@bp.get("/api/rally")
def matches():
    out = []
    for row in db.list_matches():
        mid = row["id"]
        if (DATA / "proxy" / f"{mid}.mp4").is_file():
            cuts = cuts_of(mid)
            out.append({"id": mid, "title": row["title"], "sound": (DATA / "audio" / str(mid) / "audio.json").is_file(),
                        "source": cuts["source"], "reviewed_to": cuts["reviewed_to"], "n": len(cuts["cuts"])})
    return jsonify(out)


@bp.get("/api/rally/<int:match_id>")
def match(match_id: int):
    row = db.get_match(match_id) or abort(404)
    scores = [{"t": s.time_s, "points": list(s.points), "games": list(s.games)} for s in db.summary(row).states]
    return jsonify(cuts_of(match_id) | {"scores": scores, "players": [row["player_a"], row["player_b"]],
                                          "shirts": shirts_of(match_id)})


@bp.put("/api/rally/<int:match_id>")
def save(match_id: int):
    db.get_match(match_id) or abort(404)
    data = request.get_json()
    try:
        cuts = sorted(({"start": round(float(c["start"]), 2), "end": round(float(c["end"]), 2),
                        "doubt": bool(c.get("doubt")), "touched": bool(c.get("touched"))} for c in data["cuts"]), key=lambda c: c["start"])
        reviewed = round(float(data["reviewed_to"]), 2)
        version = int(data.get("pred_version", 0))
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Cortes no válidos"), 400
    if any(c["end"] <= c["start"] for c in cuts):
        return jsonify(error="Hay un punto que acaba antes de empezar"), 400
    path = DATA / "cuts" / f"{match_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"source": "a mano", "reviewed_to": reviewed, "pred_version": version, "cuts": cuts}, indent=1), encoding="utf-8")
    tmp.replace(path)
    return jsonify(ok=True)


@bp.put("/api/rally/<int:match_id>/shirts")
def save_shirts(match_id: int):
    db.get_match(match_id) or abort(404)
    colors = request.get_json()
    if not (isinstance(colors, list) and len(colors) == 2
            and all(c is None or (isinstance(c, str) and re.fullmatch(r"#[0-9a-f]{6}", c)) for c in colors)):
        return jsonify(error="Colores no válidos"), 400
    path = DATA / "shirts" / f"{match_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(colors), encoding="utf-8")
    return jsonify(ok=True)


@bp.get("/api/rally/<int:match_id>/<path:name>")
def files(match_id: int, name: str):
    if name == "video.mp4":
        return send_from_directory(DATA / "proxy", f"{match_id}.mp4", conditional=True)
    return send_from_directory(DATA / "audio" / str(match_id), name, conditional=True)
