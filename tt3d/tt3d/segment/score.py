"""Cambios de marcador leídos por OCR con la app del proyecto raíz (``score_tracker.py``).

Fuentes, de más a menos cómoda:
- la base de datos de la app (``data/matches.db``), si el partido ya se analizó allí;
- el CSV que escribe ``score_tracker.py`` en línea de comandos;
- ejecutar ``score_tracker.py`` como subproceso con el ``.venv`` del proyecto raíz (Python 3.12 + PaddleOCR).

El marcador tiene cuatro números, de izquierda a derecha: puntos izq., juegos izq., juegos der., puntos der.
El tiempo de cada cambio es el de la primera lectura estable del nuevo marcador (muestreo de 1 s), así que
llega unos segundos después del final del punto: cuando el árbitro gira la tarjeta.
"""
from __future__ import annotations

import csv
import json
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path

Score = tuple[int, int, int, int]
ROOT = Path(__file__).resolve().parents[3]  # proyecto raíz (Table Tennis Score Tracking)


@dataclass(frozen=True)
class ScoreChange:
    t: float
    score: Score
    label: str  # etiqueta original del lector


@dataclass(frozen=True)
class PointEnd:
    t: float  # momento en que se ve el nuevo marcador
    before: Score
    after: Score
    winner: str  # "izq" | "der": lado (en la orientación del marcador ``before``) que gana el punto
    game_end: bool


def from_db(match_id: int, db: str | Path = ROOT / "data" / "matches.db") -> list[ScoreChange]:
    with sqlite3.connect(str(db)) as c:
        row = c.execute("SELECT events FROM matches WHERE id = ?", (match_id,)).fetchone()
    if row is None:
        raise KeyError(f"no hay partido {match_id} en {db}")
    return [ScoreChange(float(e["t"]), tuple(e["score"]), e.get("event", "")) for e in json.loads(row[0])]


def find_match(video_title: str, db: str | Path = ROOT / "data" / "matches.db") -> int | None:
    """Partido de la app cuyo título está contenido en el nombre del vídeo (o al revés)."""
    with sqlite3.connect(str(db)) as c:
        rows = c.execute("SELECT id, title FROM matches WHERE status = 'done'").fetchall()
    norm = lambda s: " ".join(s.lower().replace("_", " ").split())
    v = norm(video_title)
    hits = [i for i, t in rows if t and (norm(t) in v or v in norm(t))]
    return hits[-1] if hits else None


def from_csv(path: str | Path) -> list[ScoreChange]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            score = tuple(int(r[k]) for k in list(r)[2:6])
            out.append(ScoreChange(float(r["tiempo_s"]), score, r.get("evento", "")))
    return out


def run_score_tracker(video: str | Path, config: str | Path, out_csv: str | Path,
                      python: str | Path = ROOT / ".venv" / "Scripts" / "python.exe") -> list[ScoreChange]:
    """Ejecuta el lector OCR del proyecto raíz (otro intérprete: Python 3.12 + PaddleOCR)."""
    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    cfg["output_csv"] = str(out_csv)
    tmp = Path(out_csv).with_suffix(".config.json")
    tmp.write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.run([str(python), str(ROOT / "score_tracker.py"), "--config", str(tmp), "--video", str(video)],
                   cwd=ROOT, check=True)
    return from_csv(out_csv)


# ---------------------------------------------------------------------------------------------------------
def _mirror(s: Score) -> Score:
    return s[3], s[2], s[1], s[0]


def _winner(p: Score, q: Score) -> tuple[str, bool] | None:
    """Lado ganador si ``q`` es el marcador siguiente a ``p`` tras un punto (o fin de juego)."""
    p1, g1, g2, p2 = p
    q1, h1, h2, q2 = q
    if (h1, h2) == (g1, g2):
        if (q1, q2) == (p1 + 1, p2):
            return "izq", False
        if (q1, q2) == (p1, p2 + 1):
            return "der", False
        return None
    if (h1, h2) == (g1 + 1, g2):
        return "izq", True
    if (h1, h2) == (g1, g2 + 1):
        return "der", True
    return None


def point_ends(changes: list[ScoreChange]) -> tuple[list[PointEnd], list[ScoreChange]]:
    """Convierte los cambios de marcador en finales de punto. Devuelve también los cambios que no se explican
    como un punto (correcciones, saltos de varios puntos por lecturas perdidas…)."""
    ends, odd = [], []
    for a, b in zip(changes, changes[1:]):
        w = _winner(a.score, b.score)
        if w is None or w[1]:  # fin de juego: el árbitro puede girar el marcador con los jugadores
            m = _winner(a.score, _mirror(b.score))
            opts = [x for x in (w, m) if x and x[1]]
            if opts:  # gana el juego quien iba por delante en puntos
                lead = "izq" if a.score[0] > a.score[3] else "der" if a.score[3] > a.score[0] else None
                w = next((x for x in opts if x[0] == lead), opts[0])
        if w is None:
            odd.append(b)
            continue
        ends.append(PointEnd(b.t, a.score, b.score, w[0], w[1]))
    return ends, odd
