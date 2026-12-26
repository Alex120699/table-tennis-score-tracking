"""Lado con el que se golpea la bola: derecha o revés.

    tt3d\\.venv\\Scripts\\python.exe strokes.py crops        # recorta cada golpe de los partidos con 3D

Cada golpe que encontró el 3D se guarda en ``data/strokes/clips/<partido>_<punto>_<fotograma>.jpg``: una lámina de
``COLS × ROWS`` recortes del jugador que golpea, cada 2 fotogramas, con el golpe en la casilla ``HIT``.
``data/strokes/index.json`` dice de quién es cada uno y qué lado le da la regla geométrica del 3D (``rule``).
"""

from __future__ import annotations

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "tt3d"))
RUNS, OUT = ROOT / "data" / "runs3d", ROOT / "data" / "strokes"
COLS, ROWS, SIZE, STEP, HIT = 6, 3, 224, 2, 10
HEIGHT = 1080


def camera(run: Path):
    from tt3d.calib.table import calibrate
    from tt3d.io.stream import stream_info
    from tt3d.segment.points import load_match_config
    cfg = load_match_config(run / "match.yaml")
    info = stream_info(cfg.video)
    return calibrate(cfg.calibration, info.width, info.height)[0], info.width / 1920


def hits_of(match_id: int) -> list[dict]:
    """Golpes del partido con el recuadro (px a 1080) del jugador que golpea."""
    from tt3d.pose.players3d import tracks_for_point
    run = RUNS / str(match_id)
    analysis = json.loads((run / "analysis.json").read_text(encoding="utf-8"))
    players = json.loads((run / "players.json").read_text(encoding="utf-8"))
    rule = {(s["point"], s["f"]): s["kind"] for s in players["strokes"]}
    cam, scale = camera(run)
    out = []
    for p in analysis["points"]:
        folder = run / "points" / str(p["id"])
        if not p["shots"] or not (folder / "players.npz").is_file():
            continue
        scene = json.loads((folder / "scene.json").read_text(encoding="utf-8"))
        data, sel = tracks_for_point(run, p["id"], cam, scale)
        for s in p["shots"]:
            if s["who"] is None:
                continue
            idx = np.asarray(sel[scene["player_side"][s["who"]]])
            near = [k for k in np.flatnonzero(idx >= 0) if abs(k - s["f"]) <= 10]
            if not near:
                continue
            k = min(near, key=lambda k: abs(k - s["f"]))
            box = data["box"][idx[k]] * HEIGHT / float(data["H"])
            out.append({"id": f"{match_id}_{p['id']}_{s['f']}", "match": match_id, "point": p["id"], "f": s["f"],
                        "frame": scene["frame0"] + s["f"], "fps": scene["fps"], "who": s["who"], "serve": s["serve"],
                        "name": players["player_info"][s["who"]]["name"], "hand": players["player_info"][s["who"]]["hand"],
                        "side": scene["player_side"][s["who"]], "rule": rule.get((p["id"], s["f"])),
                        "box": [round(float(v), 1) for v in box]})
    return out


def cut(video: str, hits: list[dict]) -> int:
    """Recorta los golpes de un punto, descodificando el tramo una sola vez."""
    first = max(0, min(h["frame"] for h in hits) - HIT * STEP)
    count = max(h["frame"] for h in hits) + (COLS * ROWS - HIT) * STEP - first
    width = HEIGHT * 16 // 9
    proc = subprocess.Popen(["ffmpeg", "-v", "fatal", "-hwaccel", "auto", "-ss", f"{max(0, (first - 0.5) / hits[0]['fps']):.4f}", "-i", video,
                             "-frames:v", str(count), "-an", "-fps_mode", "passthrough",
                             "-vf", f"scale={width}:{HEIGHT}:flags=area", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    sheets = {h["id"]: np.zeros((ROWS * SIZE, COLS * SIZE, 3), np.uint8) for h in hits}
    for n in range(count):
        raw = proc.stdout.read(width * HEIGHT * 3)
        if len(raw) < width * HEIGHT * 3:
            break
        img = np.frombuffer(raw, np.uint8).reshape(HEIGHT, width, 3)
        for h in hits:
            d = first + n - h["frame"] + HIT * STEP
            if d % STEP or not 0 <= d // STEP < COLS * ROWS:
                continue
            r, c = divmod(d // STEP, COLS)
            x0, y0, x1, y1 = h["box"]
            side = max(y1 - y0, x1 - x0) * 1.2
            m = cv2.getAffineTransform(np.float32([[(x0 + x1 - side) / 2, (y0 + y1 - side) / 2], [(x0 + x1 + side) / 2, (y0 + y1 - side) / 2],
                                                   [(x0 + x1 - side) / 2, (y0 + y1 + side) / 2]]), np.float32([[0, 0], [SIZE, 0], [0, SIZE]]))
            sheets[h["id"]][r * SIZE:(r + 1) * SIZE, c * SIZE:(c + 1) * SIZE] = cv2.warpAffine(img, m, (SIZE, SIZE), flags=cv2.INTER_AREA)
    proc.stdout.close()
    proc.wait()
    for k, s in sheets.items():
        cv2.imwrite(str(OUT / "clips" / f"{k}.jpg"), s, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return len(hits)


def crops(ids: list[int]) -> None:
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    index = OUT / "index.json"
    known = json.loads(index.read_text(encoding="utf-8")) if index.is_file() else []
    for m in ids:
        hits = hits_of(m)
        known = [h for h in known if h["match"] != m] + hits
        index.write_text(json.dumps(known, ensure_ascii=False, indent=0), encoding="utf-8")
        video = json.loads((RUNS / str(m) / "points.json").read_text(encoding="utf-8"))["video"]
        points: dict = {}
        for h in hits:
            if not (OUT / "clips" / f"{h['id']}.jpg").is_file():
                points.setdefault(h["point"], []).append(h)
        with ThreadPoolExecutor(3) as pool:
            done = sum(pool.map(lambda hs: cut(video, hs), points.values()))
        print(m, len(hits), "golpes;", done, "recortados", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["crops"]:
        crops([int(a) for a in sys.argv[2:]] or sorted(int(p.parent.name) for p in RUNS.glob("*/analysis.json")))
    else:
        print(__doc__)
