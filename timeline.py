"""La lista única de un partido: juegos → puntos → golpes, con lo que sabe cada análisis.

    .venv\\Scripts\\python.exe timeline.py 17      # la escribe en pantalla

Cada nivel sale de quien mejor lo sabe y sirve para comprobar el siguiente:

- **marcador** (OCR): qué puntos hubo, quién ganó cada uno y, con las reglas, a quién le tocaba sacar;
- **cortes** (``rally.py`` o corregidos a mano): cuándo empieza y acaba cada punto;
- **3D**: los golpes de dentro de ese corte y quién los da;
- **modelo del esqueleto** y lo revisado en «Golpes»: derecha, revés o que no era un golpe.

Como los jugadores se alternan y se sabe quién saca, un golpe que falta se nota: si el primero lo da quien resta, no se
vio el saque; si dos seguidos son de la misma persona, falta uno en medio. ``rally`` cuenta también esos.
La lista se calcula al pedirla, así que siempre lleva lo último que se haya corregido. Solo se guarda lo que añade el
usuario: los golpes que faltaban y qué puntos ha revisado enteros (``data/timeline/notas.json``).

La revisión (``/api/timeline/muestra``) son 20 puntos al azar de los partidos que van bien, siempre los mismos: con ellos
revisados enteros, ``timeline.py medir`` dice cuántos golpes se escapan.
"""

from __future__ import annotations

import json
import random
import sys
import threading
import time

from flask import Blueprint, abort, jsonify, request, send_from_directory

import analysis3d
import db
import highlights
import strokes_web

bp = Blueprint("timeline", __name__)
MARGIN_S = 0.8  # el 3D y el corte no empiezan ni acaban en el mismo instante
NOT_HITS = ("descartado", "aire", "acabado")  # "aire": no toca la bola; "acabado": le da con el punto ya terminado
NOTES = db.DATA_DIR / "timeline" / "notas.json"
SAMPLE = {13: 7, 15: 7, 16: 6}  # puntos de cada partido en la revisión
lock = threading.Lock()
SIDES = {"derecha": "derecha", "revés": "reves"}


def notes() -> dict:
    """``added``: [{id, match, t, who, kind}]; ``reviewed``: {partido: [segundo del medio de cada punto revisado]}."""
    return json.loads(NOTES.read_text(encoding="utf-8")) if NOTES.is_file() else {"added": [], "reviewed": {}}


def save_notes(data: dict) -> None:
    NOTES.parent.mkdir(parents=True, exist_ok=True)
    analysis3d.write_atomic(NOTES, json.dumps(data, ensure_ascii=False, indent=1))


def strokes_of(match_id: int) -> list[dict] | None:
    """Golpes que encontró el 3D (``t`` en segundos del vídeo); None si no tiene. Los que el modelo o el usuario dicen
    que no lo son llevan un ``kind`` de ``NOT_HITS``."""
    run = analysis3d.run_dir(match_id)
    try:
        points = json.loads((run / "analysis.json").read_text(encoding="utf-8"))["points"]
        rows = json.loads((run / "match3d.json").read_text(encoding="utf-8"))["points"]
        fps = json.loads((run / "points.json").read_text(encoding="utf-8"))["fps"]
    except (FileNotFoundError, json.JSONDecodeError, KeyError):
        return None
    first = {r["id"]: r["frames"][0] for r in rows if r.get("frames")}
    mine = strokes_web.read("labels.json", {})
    boxes = {h["id"]: h["box"] for h in strokes_web.read("index.json", []) if h["match"] == match_id}  # px a 1080
    out = []
    for p in points:
        for s in p["shots"]:
            name = f"{match_id}_{p['id']}_{s['f']}"
            kind = mine.get(name) or SIDES.get(s["kind"], "descartado")
            if s["who"] is None:
                continue
            box = boxes.get(name)  # dónde está quien golpea: centro y parte de arriba, en fracción de la imagen
            at = [round((box[0] + box[2]) / 2 / 1920, 3), round(box[1] / 1080, 3)] if box else None
            out.append({"id": name, "at": at, "t": round((first[p["id"]] + s["f"]) / fps, 2), "who": "AB".index(s["who"]),
                        "kind": kind, "reviewed": name in mine, "speed": s["speed"], "in": s["valid"], "miss": miss_of(s), "added": False})
    for a in notes()["added"]:
        if a["match"] == match_id:
            near = min((s for s in out if s["who"] == a["who"] and s["at"]), key=lambda s: abs(s["t"] - a["t"]), default=None)
            same = min((s for s in out if s["who"] == a["who"] and not s["added"]), key=lambda s: abs(s["t"] - a["t"]), default=None)
            if same and abs(same["t"] - a["t"]) < 0.2:  # el 3D ya lo encuentra: es el mismo golpe
                same.update(kind=a["kind"], reviewed=True)
                continue
            at = near["at"] if near and abs(near["t"] - a["t"]) < 5 else None
            out.append({"id": a["id"], "at": at, "t": a["t"], "who": a["who"], "kind": a["kind"], "reviewed": True, "speed": None,
                        "in": None, "miss": None, "added": True})
    return sorted(out, key=lambda s: s["t"])


def miss_of(shot: dict) -> str | None:
    """Por dónde se va la bola de un golpe que no entra: ``red``, ``fuera`` o None si no se vio."""
    if shot["valid"]:
        return None
    if shot["net_touch"] or (shot["clearance"] is not None and shot["clearance"] < 0):
        return "red"
    return "fuera" if shot["land"] and not shot["land"]["inside"] else None


def winner_of(before: list[list[int]], after: list[list[int]]) -> int | None:
    """Quién ganó el punto que lleva de un marcador ([puntos, juegos]) al siguiente; None si no es un solo punto."""
    (p0, g0), (p1, g1) = before, after
    a, b = (g0, g1) if g0 != g1 else (p0, p1)
    d = (b[0] - a[0], b[1] - a[1])
    return {(1, 0): 0, (0, 1): 1}.get(d)


def ending_of(strokes: list[dict], winner: int | None) -> str | None:
    """Cómo acaba el punto. Si el último golpe es de quien lo gana, el rival no llegó a darle: ``ganador`` o
    ``saque_directo``. Si es del otro, falló: ``saque_fallado``, ``red``, ``fuera`` o ``fallo`` si no se vio por dónde.
    Si ese golpe entró y aun así perdió, es que falta el siguiente, y no se sabe: None."""
    if not strokes or winner is None:
        return None
    last, serve = strokes[-1], len(strokes) == 1 and strokes[-1]["serve"]
    if last["who"] == winner:
        return "saque_directo" if serve else "ganador"
    if last["in"]:
        return None
    return "saque_fallado" if serve else last["miss"] or "fallo"


def kinds_of(cuts: list) -> list[str]:
    """Qué es cada corte: ``punto``, ``sin_marcador`` (se jugó, pero el marcador saltó varios de golpe), ``repetido``
    (saque que se repite: no cambia nada) o ``cambio`` (el juego ya había acabado: solo se pone a cero)."""
    out: list[str] = []
    group: list = []
    for c in cuts:
        group.append(c)
        if c.before == c.after:
            continue
        (p0, g0), (p1, g1) = c.before, c.after
        over = max(p0) >= 11 and abs(p0[0] - p0[1]) >= 2
        steps = 1 if g0 != g1 else sum(p1) - sum(p0)
        if g0 != g1 and over:
            out += ["repetido"] * (len(group) - 1) + ["cambio"]
        elif steps == 1 and winner_of(c.before, c.after) is not None:
            out += ["repetido"] * (len(group) - 1) + ["punto"]
        else:
            out += ["sin_marcador"] * len(group)
        group = []
    return out + ["repetido"] * len(group)


def build(match_id: int) -> dict | None:
    """La lista del partido, o None si todavía no tiene cortes."""
    row = db.get_match(match_id)
    try:
        cuts = highlights.cuts_from_rallies(match_id) if row else None
    except SystemExit:  # sin marcadores leídos
        cuts = None
    if cuts is None:
        return None
    strokes = strokes_of(match_id)
    left = list(strokes or [])
    done = notes()["reviewed"].get(str(match_id), [])
    points, n = [], 0
    for i, (c, kind) in enumerate(zip(cuts, kinds_of(cuts))):
        if kind == "cambio":
            continue
        scored = kind != "repetido"
        n += scored
        winner = winner_of(c.before, c.after) if kind == "punto" else None
        after = c.after[0]
        if winner is not None and c.before[1] != c.after[1]:  # el marcador ya está a cero: así acabó el juego
            after = [c.before[0][0] + (winner == 0), c.before[0][1] + (winner == 1)]
        end = min(c.end + MARGIN_S, cuts[i + 1].start if i + 1 < len(cuts) else c.end + MARGIN_S)
        inside = [s for s in left if c.start - MARGIN_S <= s["t"] <= end]
        left = [s for s in left if s not in inside]
        over = next((s["t"] for s in inside if s["kind"] == "acabado"), None)
        for s in inside:  # lo que viene después de un golpe con el punto ya acabado tampoco es del punto
            if over is not None and s["t"] > over and s["kind"] not in NOT_HITS and not s["reviewed"]:
                s["kind"] = "acabado"
        dropped = [s for s in inside if s["kind"] in NOT_HITS]
        inside = [s for s in inside if s["kind"] not in NOT_HITS]
        checks, missing = [], 0
        if strokes is not None and not inside:
            checks.append("sin_golpes")
        for k, s in enumerate(inside):
            s["serve"] = k == 0 and (c.server is None or s["who"] == c.server)
        if inside and not inside[0]["serve"]:
            checks.append("falta_saque")
            missing += 1
        gaps = sum(a["who"] == b["who"] for a, b in zip(inside, inside[1:]))
        if gaps:
            checks.append("falta_golpe")
            missing += gaps
        ending = ending_of(inside, winner)
        if inside and winner is not None and ending is None:
            checks.append("falta_final")
            missing += 1
        if c.source == "aprox":
            checks.append("corte_aproximado")
        points.append({"match": match_id, "players": [row["player_a"], row["player_b"]],
                       "done": any(c.start <= t <= c.end for t in done), "n": n if scored else None, "kind": kind, "game": sum(c.before[1]) + 1, "start": c.start, "end": c.end,
                       "seconds": round(c.end - c.start, 1), "cut": c.source, "before": c.before[0], "after": after,
                       "server": c.server, "winner": winner,
                       "strokes": inside, "dropped": dropped, "ending": ending, "rally": len(inside) + missing if inside else None, "checks": checks})
    return {"id": match_id, "title": row["title"], "players": [row["player_a"], row["player_b"]],
            "has_strokes": strokes is not None, "points": points, "outside": sum(s["kind"] not in NOT_HITS for s in left), "summary": summary(points)}


def summary(points: list[dict]) -> dict:
    scored = [p for p in points if p["n"]]
    known = [p for p in scored if p["strokes"]]
    return {"points": len(scored), "repeats": len(points) - len(scored),
            "play_s": round(sum(p["seconds"] for p in scored)), "with_strokes": len(known),
            "complete": sum(not p["checks"] for p in known), "strokes": sum(len(p["strokes"]) for p in known),
            "rally_mean": round(sum(p["rally"] for p in known) / len(known), 1) if known else None}


@bp.get("/lista")
def page():
    return send_from_directory(highlights.rally_web.ROOT / "static", "lista.html")


@bp.get("/api/timeline")
def matches():
    out = []
    for row in db.list_matches():
        found = highlights.rally_web.cuts_of(row["id"])
        if found["source"] in ("red", "a mano"):
            out.append({"id": row["id"], "title": row["title"],
                        "strokes": (analysis3d.run_dir(row["id"]) / "analysis.json").is_file()})
    return jsonify(out)


def sample() -> dict:
    """Los puntos de la revisión, siempre los mismos: se eligen una vez y se guarda en qué segundo están."""
    path = NOTES.with_name("muestra.json")
    built = {m: build(m) for m in SAMPLE}
    built = {m: b["points"] for m, b in built.items() if b and b["has_strokes"]}
    if not path.is_file():
        rng = random.Random(7)
        chosen = {m: sorted(round((p["start"] + p["end"]) / 2, 2) for p in rng.sample([p for p in ps if p["kind"] == "punto"], SAMPLE[m]))
                  for m, ps in built.items()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(chosen), encoding="utf-8")
    chosen = json.loads(path.read_text(encoding="utf-8"))
    points = [p for m, ps in built.items() for p in ps if any(p["start"] <= t <= p["end"] for t in chosen.get(str(m), []))]
    return {"id": "muestra", "title": "Revisión", "has_strokes": True, "points": points, "summary": summary(points),
            "done": sum(p["done"] for p in points)}


def measure() -> str:
    """Lo que falla la detección en los puntos de la revisión ya revisados enteros. Lo que da por golpe el modelo se mira en
    sus predicciones sin haber visto ese partido, no en lo que ya corrigió el usuario."""
    points = [p for p in sample()["points"] if p["done"]]
    pred = strokes_web.read("predicciones.json", {})
    real = [s for p in points for s in p["strokes"]]
    missed = [s for s in real if s["added"]]
    ghosts = [s for p in points for s in p["dropped"]]
    kept = [s for s in ghosts if s["id"] in pred and max(range(3), key=pred[s["id"]].__getitem__) != 2]
    lost = [s for s in real if s["id"] in pred and max(range(3), key=pred[s["id"]].__getitem__) == 2]
    clean = sum(not any(s["added"] for s in p["strokes"]) for p in points)
    return (f"{len(points)} puntos revisados · {len(real)} golpes de verdad · no detectados {len(missed)} · detectados pero descartados "
            f"por el modelo {len(lost)} · de más {len(ghosts)}, de los que el modelo quita {len(ghosts) - len(kept)} · puntos sin ningún golpe perdido {clean}")


@bp.get("/api/timeline/muestra")
def sample_points():
    with lock:
        return jsonify(sample())


@bp.post("/api/timeline/<int:match_id>/strokes")
def add_stroke(match_id: int):
    data = request.get_json(silent=True) or {}
    db.get_match(match_id) or abort(404)
    if data.get("who") not in (0, 1) or data.get("kind") not in ("derecha", "reves") or not isinstance(data.get("t"), (int, float)):
        abort(400, "Golpe no válido")
    with lock:
        saved = notes()
        stroke = {"id": f"m{match_id}_{time.time_ns() // 1000}", "match": match_id, "t": round(float(data["t"]), 2),
                  "who": data["who"], "kind": data["kind"]}
        saved["added"].append(stroke)
        save_notes(saved)
    return jsonify(id=stroke["id"])


@bp.put("/api/timeline/strokes/<name>")
def change_stroke(name: str):
    """Cambia un golpe añadido a mano; marcarlo como que no es golpe lo borra."""
    kind = (request.get_json(silent=True) or {}).get("kind")
    if kind not in strokes_web.LABELS:
        abort(400, "Etiqueta no válida")
    with lock:
        saved = notes()
        stroke = next((a for a in saved["added"] if a["id"] == name), None) or abort(404)
        if kind in NOT_HITS:
            saved["added"].remove(stroke)
        else:
            stroke["kind"] = kind
        save_notes(saved)
    return jsonify(ok=True)


@bp.put("/api/timeline/<int:match_id>/reviewed")
def review(match_id: int):
    data = request.get_json(silent=True) or {}
    try:
        start, end, done = float(data["start"]), float(data["end"]), bool(data["done"])
    except (KeyError, TypeError, ValueError):
        abort(400, "Punto no válido")
    with lock:
        saved = notes()
        times = [t for t in saved["reviewed"].get(str(match_id), []) if not start <= t <= end]
        saved["reviewed"][str(match_id)] = sorted(times + [round((start + end) / 2, 2)] * done)
        save_notes(saved)
    return jsonify(ok=True)


@bp.get("/api/timeline/<int:match_id>")
def match(match_id: int):
    return jsonify(build(match_id) or abort(404))


if __name__ == "__main__":
    if sys.argv[1:] == ["medir"]:
        sys.exit(print(measure()))
    data = build(int(sys.argv[1])) or sys.exit("Este partido todavía no tiene los cortes de los puntos")
    for p in data["points"]:
        line = " ".join(f"{data['players'][s['who']].split()[0]}:{s['kind'][0].upper()}" for s in p["strokes"])
        print(f"{p['n'] or '-':>3} J{p['game']} {p['before'][0]}-{p['before'][1]} {p['start']:7.1f}s {p['seconds']:4.1f}s  {line}  {' '.join(p['checks'])}")
    print(data["summary"], "golpes fuera de los cortes:", data["outside"])
