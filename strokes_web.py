"""Pantalla «Golpes» (``/golpes``): ver y corregir si cada golpe es de derecha o de revés.

Los recortes los prepara ``strokes.py crops``; las etiquetas automáticas están en
``data/strokes/agentes/consenso.json`` y lo que marca el usuario, que manda, en ``data/strokes/labels.json``
({id: "derecha" | "reves" | "descartado" | "aire" | "acabado"}) y con eso se entrena y se mide el modelo. "aire" es quien hace el
gesto pero no toca la bola: no cuenta como golpe, y tampoco se usa para entrenar, porque el gesto es de verdad.
"acabado" es quien le da a la bola con el punto ya terminado: igual, el gesto es de verdad pero no es del punto.
"""

from __future__ import annotations

import json
import re
import threading

import cv2
from flask import Blueprint, abort, jsonify, request, send_from_directory

from rally_web import ROOT

DATA = ROOT / "data" / "strokes"
KINDS = ("derecha", "reves", "descartado")  # en el orden de la red
LABELS = (*KINDS, "aire", "acabado")
bp = Blueprint("strokes", __name__)
STRIP = 160
lock = threading.Lock()


def read(name: str, default):
    path = DATA / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else default


@bp.get("/golpes")
def page():
    return send_from_directory(ROOT / "static", "golpes.html")


@bp.get("/api/strokes")
def strokes():
    hits = [h for h in read("index.json", []) if (DATA / "clips" / f"{h['id']}.jpg").is_file()]
    auto, pred = read("agentes/consenso.json", {}), read("predicciones.json", {})
    out = []
    for h in hits:
        a, p = auto.get(h["id"], {}), pred.get(h["id"])
        kind = {"F": "derecha", "B": "reves", "?": "descartado"}.get(a.get("label"))
        # dudoso: los que etiquetaron no coinciden o no lo veían claro, o la red (sin haber visto ese partido) dice otra cosa
        model = KINDS[max(range(3), key=p.__getitem__)] if p else None
        out.append({k: h[k] for k in ("id", "match", "point", "name", "serve")}
                   | {"auto": kind, "model": model, "doubt": kind is None or a.get("conf", 3) < 3 or (model is not None and model != kind)})
    return jsonify(hits=out, labels=read("labels.json", {}))


@bp.get("/api/strokes/<name>/strip.jpg")
def strip(name: str):
    """Los 18 recortes en una tira pequeña: la lista los anima sin bajar la lámina entera."""
    if not re.fullmatch(r"\d+_\d+_\d+", name) or not (DATA / "clips" / f"{name}.jpg").is_file():
        abort(404)
    path = DATA / "strips" / f"{name}.jpg"
    if not path.is_file():
        img = cv2.imread(str(DATA / "clips" / f"{name}.jpg"))
        img = cv2.resize(img, (6 * STRIP, 3 * STRIP), interpolation=cv2.INTER_AREA)
        path.parent.mkdir(exist_ok=True)
        ok, data = cv2.imencode(".jpg", cv2.hconcat([img[r * STRIP:(r + 1) * STRIP] for r in range(3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        tmp = path.with_name(f"{name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(data.tobytes())
        tmp.replace(path)
    return send_from_directory(path.parent, path.name, max_age=86400)


@bp.get("/api/strokes/<name>.jpg")
def clip(name: str):
    if not re.fullmatch(r"\d+_\d+_\d+", name):
        abort(404)
    return send_from_directory(DATA / "clips", f"{name}.jpg", max_age=86400)


@bp.put("/api/strokes/<name>")
def label(name: str):
    kind = (request.get_json(silent=True) or {}).get("kind")
    if kind is not None and kind not in LABELS:
        abort(400, "Etiqueta no válida")
    if not any(h["id"] == name for h in read("index.json", [])):
        abort(404)
    with lock:
        labels = read("labels.json", {})
        if kind is None:
            labels.pop(name, None)
        else:
            labels[name] = kind
        tmp = DATA / "labels.tmp"
        tmp.write_text(json.dumps(labels, indent=0), encoding="utf-8")
        tmp.replace(DATA / "labels.json")
    return jsonify(ok=True)
