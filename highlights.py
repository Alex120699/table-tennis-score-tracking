"""Vídeo resumen de un partido: solo los puntos, sin los tiempos muertos, con un marcador de retransmisión.

    python highlights.py 17                 # data/highlights/17.mp4
    python highlights.py 17 --list          # solo muestra los cortes
    python highlights.py 17 --height 1080   # más ligero que el 4K
    python highlights.py 17 --limit 8       # los 8 primeros puntos, para probar

Usa los cortes corregidos en la pantalla «Puntos y sonido» o, si no hay, los que propone la red (``rally.py``).
Con ``--classic``, o si el partido no tiene ninguno, se usa el método anterior, que necesita el 3D: cada cambio de marcador acota un
punto (acaba antes de ese cambio y empieza después del anterior), y dentro de ese hueco se busca

1. el punto que ya separó el 3D (``points.json``), si lo encontró con seguridad, o
2. la última ráfaga de bola en movimiento en las detecciones de la red de bola, o
3. si no hay ninguna, los segundos anteriores al cambio de marcador (``aprox``, conviene revisarlos).

Los cortes se guardan en ``data/highlights/<id>.json``. Se pueden corregir a mano (``start`` / ``end`` en
segundos del vídeo, o borrar un punto) y volver a montar el vídeo con ``--cuts``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import analysis3d
import db
import rally_audio
import rally_web
import stats

OUT_DIR = db.THUMBS_DIR.parent / "highlights"

BIN_S = 0.1  # resolución de la señal de movimiento
MIN_MOTION = 20.0  # píxeles horizontales por intervalo para contar como bola en juego
MAX_GAP_S = 1.5  # huecos menores siguen siendo el mismo punto
STRONG = 0.3  # una ráfaga vale si recorre al menos esta fracción de un punto típico
SCORE_LAG_S = 1.0  # el árbitro tarda al menos esto en pasar el marcador
WEAK_GAP_S = 2.5  # con la bola tapada a ratos, las ráfagas flojas se juntan con huecos mayores
MIN_RALLY_S = 3.0  # el saque suele quedar tapado por el jugador: nunca se empieza más tarde que esto
FALLBACK_S = 5.5
MAX_LAG_S = 5.0  # el marcador casi siempre cambia antes de esto; si no, se sospecha del corte
LATE_MOTION = 200.0  # recorrido (px) para creerse una ráfaga floja posterior a un corte sospechoso
PRE_S, POST_S = 1.0, 1.8  # margen antes del saque y después de la última bola
WORKERS = 4  # puntos que se codifican a la vez
REVEAL_S = 0.6  # el marcador cambia esto después de acabar el punto


@dataclass
class Cut:
    start: float
    end: float
    change: float  # cuándo pasa el marcador de ``before`` a ``after``
    before: list[list[int]]  # [[puntos A, puntos B], [juegos A, juegos B]]
    after: list[list[int]]
    server: int | None
    source: str  # "red", "a mano", "3d", "bola" o "aprox"


def ball_motion(detections: dict[int, list], n_frames: int, fps: float) -> np.ndarray:
    """Recorrido horizontal de la bola (px) en cada intervalo de ``BIN_S``."""
    motion = np.zeros(n_frames + 2)
    frames = [f for f in sorted(detections) if detections[f]]
    for a, b in zip(frames, frames[1:]):
        gap = b - a
        if gap > 4:
            continue
        # el par más parecido a una bola en vuelo; lo quieto (< 3 px) y los saltos (> 60 px) no cuentan
        steps = [(abs(v - 12), abs(q[0] - p[0])) for p in detections[a] for q in detections[b]
                 if 3 <= (v := np.hypot(q[0] - p[0], q[1] - p[1]) / gap) <= 60]
        if steps:
            motion[b] += min(steps)[1]
    width = int(round(fps * BIN_S))
    n = n_frames // width
    return motion[:n * width].reshape(n, width).sum(1)


def bursts(motion: np.ndarray, dt: float, max_gap: float = MAX_GAP_S) -> list[tuple[float, float, float]]:
    """Ráfagas (inicio, fin, recorrido total) de bola en movimiento."""
    out: list[list[int]] = []
    for i in np.flatnonzero(motion >= MIN_MOTION):
        if out and (i - out[-1][1]) * dt <= max_gap:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a * dt, (b + 1) * dt, float(motion[a:b + 1].sum())) for a, b in out]


def score_states(row, duration: float) -> list[tuple[list[int], list[int], float]]:
    """(puntos, juegos, instante) de cada marcador, con el 0-0 inicial y el punto final si no se llegaron a leer."""
    summary = db.summary(row)
    states = [([*s.points], [*s.games], s.time_s) for s in summary.states]
    if not states:
        raise SystemExit("El partido no tiene marcadores leídos")
    # antes de la primera lectura solo hay punto que enseñar si el vídeo empieza con el partido
    first = states[0]
    if sum(first[0]) == 1 and sum(first[1]) == 0:
        states.insert(0, ([0, 0], [0, 0], 0.0))
    if summary.winner is not None and summary.games:  # el último punto no se suele marcar
        games = list(states[-1][1])
        if sum(games) < sum(summary.games_won):
            games[summary.winner] += 1
            states.append((list(summary.games[-1].points), games, duration))
    return states


def cuts_from_rallies(match_id: int) -> list[Cut] | None:
    """Los tramos de la red (o los corregidos a mano) con el marcador que toca en cada uno."""
    row = db.get_match(match_id)
    if row is None:
        raise SystemExit(f"No existe el partido {match_id}")
    found = rally_web.cuts_of(match_id)
    if found["source"] not in ("red", "a mano"):
        return None
    duration = float(row["duration"])
    spans = []
    for c in found["cuts"]:
        # de un partido corregido a medias, lo que falta por revisar sigue siendo propuesta de la red
        if found["source"] == "a mano" and (c["start"] < found["reviewed_to"] or c.get("touched")):
            spans.append((c["start"], c["end"], "a mano", False))
        else:
            spans.append((c["start"], min(duration, c["end"] + 0.3), "red", c["doubt"]))
    states = score_states(row, duration)
    cuts: list[Cut] = []
    for i, ((p0, g0, t0), (p1, g1, t1)) in enumerate(zip(states, states[1:])):
        last = t1 >= duration
        inside = [s for s in spans if (t0 if i else -1) < (s[0] + s[1]) / 2 <= t1]
        steps = 1 if g0 != g1 else sum(p1) - sum(p0)
        if any(not s[3] for s in inside):  # si el punto está claro, lo dudoso de alrededor sobra
            inside = [s for s in inside if not s[3]]
        if steps == 1 and not last and all(s[2] == "red" for s in inside):  # antes del punto bueno puede haber un saque a la red que se repite
            inside = inside[-1:]
        if last:
            inside = inside[:1]  # después solo quedan los saludos
        elif not inside and steps == 1:  # hubo punto y no se encontró: mejor que sobre a perderlo
            floor = max(t0, cuts[-1].end if cuts else 0.0)
            if t1 - floor > 2:
                inside = [(max(floor, t1 - 9.0), t1, "aprox", True)]
        for k, (a, b, source, _) in enumerate(inside):
            a = max(a, cuts[-1].end) if cuts else a
            if b - a < 1:
                continue
            final = k == len(inside) - 1
            server = stats.server_of(sum(g0), tuple(p0), row["first_server"]) \
                if steps == 1 and row["first_server"] in (0, 1) else None
            cuts.append(Cut(round(a, 2), round(b, 2), round(max(a, b - 0.9), 2), [p0, g0], [p1, g1] if final else [p0, g0],
                            server, source))
    return cuts


def find_cuts(match_id: int) -> list[Cut]:
    row = db.get_match(match_id)
    if row is None:
        raise SystemExit(f"No existe el partido {match_id}")
    run = analysis3d.run_dir(match_id)
    detections = sorted(run.glob("detections_*.json"), key=lambda p: p.stat().st_mtime)
    if not detections or not (run / "points.json").is_file():
        raise SystemExit("Este partido no tiene análisis 3D: hace falta para saber cuándo está la bola en juego")
    seg = json.loads((run / "points.json").read_text(encoding="utf-8"))
    det = {int(f): [p for p in v if p[2] >= 0.3]
           for f, v in json.loads(detections[-1].read_text())["detections"].items()}
    fps, duration = seg["fps"], seg["frames"] / seg["fps"]
    motion = ball_motion(det, seg["frames"], fps)
    dt = int(round(fps * BIN_S)) / fps
    found, loose = bursts(motion, dt), bursts(motion, dt, WEAK_GAP_S)
    sure = [(p["t_start"], p["t_end"]) for p in seg["points"] if not p["flags"]]
    typical = np.median([motion[int(a / dt):int(b / dt) + 1].sum() for a, b in sure]) if sure else 1000.0
    strong = [b for b in found if b[2] >= STRONG * typical]

    states = score_states(row, duration)
    cuts: list[Cut] = []
    floor = 0.0  # final del último corte: nada se enseña dos veces
    for (p0, g0, t0), (p1, g1, t1) in zip(states, states[1:]):
        last = t1 >= duration
        lo, hi = max(t0 - 0.5, floor), t1 if last else t1 - SCORE_LAG_S
        steps = 1 if g0 != g1 else sum(p1) - sum(p0)
        if steps < 1:  # corrección del marcador, no un punto
            continue
        in3d = [(a, b, "3d") for a, b in sure if a >= lo and b <= t1 + 0.5]
        ball = [(max(min(a, b - MIN_RALLY_S), lo), min(b, t1), "bola") for a, b, _ in strong if b > lo and a < hi]
        if last:  # tras la última lectura ya solo queda un punto; lo que siga son saludos
            chosen = (in3d or ball)[:1]
        elif steps > 1:  # faltan lecturas: se enseñan todas las ráfagas del hueco
            chosen = ball or in3d
        else:
            chosen = in3d[-1:] or ball[-1:]
        if not chosen:
            weak = [b for b in loose if b[1] > lo and b[0] < hi]
            top = max((b[2] for b in weak), default=0)
            a, b = next(((b[0], b[1]) for b in reversed(weak) if b[2] >= 0.4 * top), (hi - FALLBACK_S - 2, hi))
            b = min(b, t1)
            chosen = [(max(lo, min(a, b - FALLBACK_S)), b, "aprox")]
        if steps == 1 and not last and chosen[0][2] != "3d" and t1 - chosen[0][1] > MAX_LAG_S:
            # acaba mucho antes del cambio: puede ser la bola que se pasan antes de sacar y no el punto
            a, b, source = chosen[0]
            later = [x for x in found if x[0] > b and x[0] < hi and x[2] >= LATE_MOTION]
            if later:
                end = min(later[-1][1], t1)
                chosen = [(max(lo, min(later[-1][0], end - FALLBACK_S)), end, "aprox")]
            elif source == "aprox":  # sin más pistas, se alarga hasta el cambio para no perder el punto
                chosen = [(a, hi, "aprox")]
        server = None
        if row["first_server"] in (0, 1):
            server = stats.server_of(sum(g0), tuple(p0), row["first_server"])
        for k, (a, b, source) in enumerate(chosen):
            final = k == len(chosen) - 1
            start, end = max(a - PRE_S, floor), min(b + POST_S, duration)
            if end - start < 1:
                continue
            after = [p1, g1] if final else [p0, g0]
            cuts.append(Cut(round(start, 2), round(end, 2), round(min(b + REVEAL_S, end), 2), [p0, g0], after,
                            server if steps == 1 else None, source))
            floor = end
    return cuts


# --------------------------------------------------------------------------- marcador

def font(bold: bool, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)


def scoreboard(path: Path, names: tuple[str, str], title: str, score: list[list[int]], server: int | None,
               height: int, shirts: list[str | None]) -> None:
    """PNG transparente con el marcador: una fila por jugador con saque, juegos ganados y puntos."""
    k = height / 1080 * 2  # se dibuja al doble y se reduce, para que los bordes salgan suaves
    px = lambda v: int(round(v * k))
    points, games = score
    f_name, f_num, f_title = font(True, px(27)), font(True, px(31)), font(False, px(18))
    name_w = max(f_name.getlength(n) for n in names) + px(70)
    row_h, cell = px(50), px(54)
    title_h = px(32) if title else 0
    w, h = int(name_w + 2 * cell), title_h + 2 * row_h
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), px(8), fill=(13, 22, 33, 235))
    if title:
        d.text((px(16), title_h / 2), title, font=f_title, fill=(176, 192, 208, 255), anchor="lm")
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, w - 1, h - 1), px(8), fill=255)
    for i, name in enumerate(names):
        y = title_h + i * row_h
        d.rectangle((name_w, y, name_w + cell, y + row_h), fill=(33, 49, 66, 255))
        d.rectangle((name_w + cell, y, w, y + row_h), fill=(255, 122, 41, 255))
        if shirts[i]:  # el borde claro la separa del fondo aunque la camiseta sea oscura
            d.rectangle((0, y, px(11), y + row_h), fill=shirts[i])
            d.line((px(11), y, px(11), y + row_h), fill=(255, 255, 255, 110), width=max(1, px(1)))
        d.line((0, y, w, y), fill=(60, 78, 96, 255), width=max(1, px(1)))
        if server == i:
            r = px(6)
            d.ellipse((px(28) - r, y + row_h / 2 - r, px(28) + r, y + row_h / 2 + r), fill=(255, 122, 41, 255))
        d.text((px(46), y + row_h / 2), name, font=f_name, fill="white", anchor="lm")
        d.text((name_w + cell / 2, y + row_h / 2), str(games[i]), font=f_num, fill="white", anchor="mm")
        d.text((name_w + cell * 1.5, y + row_h / 2), str(points[i]), font=f_num, fill=(13, 22, 33), anchor="mm")
    img.putalpha(Image.composite(img.getchannel("A"), Image.new("L", (w, h), 0), mask))
    img.resize((w // 2, h // 2), Image.LANCZOS).save(path)


# --------------------------------------------------------------------------- montaje

def best_video(match_id: int, video_path: str) -> tuple[Path, bool]:
    """El vídeo del partido con más calidad que haya en disco (el 4K del 3D, si está) y si tiene sonido."""
    sound = rally_audio.source(match_id, video_path)
    return (sound, True) if sound else (Path(video_path), False)


def video_height(video: Path) -> int:
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return int(res.stdout.strip().strip(","))


def is_hlg(video: Path) -> bool:
    res = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=color_transfer",
                          "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=True)
    return "arib-std-b67" in res.stdout


# luz (1 = blanco de referencia) -> señal de salida
TONE = ([0, .0005, .002, .006, .0195, .0435, .08, .1225, .1765, .247, .351, .5, .68, .9, 1.25, 1.7, 2.5, 3.2, 4.93],
        [0, .018, .042, .068, .120, .173, .232, .285, .335, .396, .465, .542, .621, .700, .801, .880, .928, .953, 1])


def hlg_to_sdr(path: Path, n: int = 49) -> None:
    """Tabla de color (.cube) de HDR (HLG, BT.2020) a vídeo normal (BT.709).

    Sin ella el MP4 sale pálido en los reproductores que no entienden HDR, y el marcador con otro color.
    """
    x = np.linspace(0, 1, n)
    b, g, r = np.meshgrid(x, x, x, indexing="ij")  # en un .cube el rojo es el que cambia más rápido
    e = np.stack([r, g, b], -1).reshape(-1, 3)
    a_, b_, c_ = 0.17883277, 0.28466892, 0.55991073
    scene = np.where(e <= 0.5, e ** 2 / 3, (np.exp((e - c_) / a_) + b_) / 12)
    luma = scene @ [0.2627, 0.6780, 0.0593]
    light = scene * np.maximum(luma, 1e-9)[:, None] ** 0.2 * 1000 / 203  # 1 = blanco de referencia
    light = np.maximum(light @ np.array([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083], [-0.0182, -0.1006, 1.1187]]).T, 0)
    # curva medida comparando con la versión normal que hace YouTube del mismo vídeo (partidos 13 y 16)
    peak = light.max(1)
    out = np.interp(peak, *TONE) ** 2.4 / np.maximum(peak, 1e-9)
    out = np.clip(light * out[:, None], 0, 1) ** (1 / 2.4)
    path.write_text(f"LUT_3D_SIZE {n}\n" + "\n".join("%.5f %.5f %.5f" % tuple(v) for v in out) + "\n")


def short_title(row) -> str:
    """«Club A vs Club B» de «Club A vs Club B - Fulano vs Mengano»."""
    title = row["title"] or ""
    return title.rsplit(" - ", 1)[0] if " - " in title else ""


class Stopped(Exception):
    """Se ha pedido parar el montaje."""


def run_ffmpeg(cmd: list[str], cwd: str, stop: threading.Event | None) -> None:
    """Como ``subprocess.run(check=True)``, pero se corta en cuanto se pide parar."""
    proc = subprocess.Popen(cmd, cwd=cwd)
    while proc.poll() is None:
        if stop and stop.is_set():
            proc.kill()
            proc.wait()
            raise Stopped
        try:
            proc.wait(0.2)
        except subprocess.TimeoutExpired:
            pass
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, cmd[0])


def render(match_id: int, cuts: list[Cut], out: Path, height: int | None,
           progress: Callable[[int], None] | None = None, stop: threading.Event | None = None) -> None:
    row = db.get_match(match_id)
    names = (row["player_a"], row["player_b"])
    title = short_title(row)
    shirts = rally_web.shirts_of(match_id)
    video, has_sound = best_video(match_id, row["video_path"])
    source_height = video_height(video)
    height = min(height or source_height, source_height)
    print(f"  {source_height}p -> {height}p{'' if has_sound else ', sin sonido'}")
    margin = round(height * 0.04)
    hdr = is_hlg(video)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tone = ""
        if hdr:
            hlg_to_sdr(Path(tmp) / "sdr.cube")
            tone = (",scale=in_color_matrix=bt2020,format=gbrp10le,lut3d=file=sdr.cube:interp=tetrahedral,"
                    "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709")

        def encode(i: int) -> str:
            if stop and stop.is_set():
                raise Stopped
            c = cuts[i]
            a, b, part = (Path(tmp) / f"{i}{s}" for s in ("a.png", "b.png", ".mp4"))
            scoreboard(a, names, title, c.before, c.server, height, shirts)
            scoreboard(b, names, title, c.after, None, height, shirts)
            length, change = c.end - c.start, c.change - c.start
            graph = (f"[0:v]scale=-2:{height},fps=60{tone},format=yuv420p[v];"
                     f"[v][1:v]overlay={margin}:{margin}:enable='lt(t,{change:.3f})'[x];"
                     f"[x][2:v]overlay={margin}:{margin}:enable='gte(t,{change:.3f})',setsar=1[o];"
                     f"[{0 if has_sound else 3}:a]aresample=48000,afade=t=in:d=0.05,afade=t=out:st={length - 0.08:.3f}:d=0.08[s]")
            run_ffmpeg(["ffmpeg", "-v", "error", "-y", "-hwaccel", "auto", "-ss", f"{c.start:.3f}",
                            "-t", f"{length:.3f}", "-i", str(video), "-i", str(a), "-i", str(b),
                            *([] if has_sound else ["-f", "lavfi", "-t", f"{length:.3f}", "-i", "anullsrc=r=48000:cl=stereo"]),
                            "-filter_complex", graph, "-map", "[o]", "-map", "[s]",
                            "-c:v", "h264_nvenc", "-preset", "p1", "-cq", "28", "-b:v", "0", "-c:a", "aac",
                            "-b:a", "160k", "-ac", "2", "-video_track_timescale", "60000", str(part)], tmp, stop)
            return f"file '{part.as_posix()}'"

        parts = []
        with ThreadPoolExecutor(WORKERS) as pool:
            for part in pool.map(encode, range(len(cuts))):
                parts.append(part)
                if progress:
                    progress(len(parts))
                print(f"\r  {len(parts)}/{len(cuts)} puntos", end="", flush=True)
        print()
        listing = Path(tmp) / "partes.txt"
        listing.write_text("\n".join(parts), encoding="utf-8")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(listing),
                        "-c", "copy", "-movflags", "+faststart", str(out)], check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Vídeo resumen de un partido: solo los puntos, con marcador")
    ap.add_argument("match_id", type=int)
    ap.add_argument("--list", action="store_true", help="solo calcula y muestra los cortes")
    ap.add_argument("--cuts", action="store_true", help="usa los cortes guardados (corregidos a mano)")
    ap.add_argument("--classic", action="store_true", help="método anterior, sin la red")
    ap.add_argument("--limit", type=int, help="solo los primeros N puntos")
    ap.add_argument("--height", type=int, help="altura del vídeo; por defecto la del original (2160 si es 4K)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    saved = OUT_DIR / f"{args.match_id}.json"
    if args.cuts:
        cuts = [Cut(**c) for c in json.loads(saved.read_text(encoding="utf-8"))]
    else:
        cuts = None if args.classic else cuts_from_rallies(args.match_id)
        if cuts is None:
            cuts = find_cuts(args.match_id)
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        saved.write_text("[\n" + ",\n".join(json.dumps(asdict(c)) for c in cuts) + "\n]\n", encoding="utf-8")
    if args.list:
        for c in cuts:
            print(f"{c.start:8.2f} - {c.end:8.2f}  ({c.end - c.start:4.1f} s)  {c.before} -> {c.after}  {c.source}")
    count = {s: sum(c.source == s for c in cuts) for s in dict.fromkeys(c.source for c in cuts)}
    print(f"{len(cuts)} puntos, {sum(c.end - c.start for c in cuts) / 60:.1f} min  {count}")
    if not args.list:
        out = args.out or OUT_DIR / f"{args.match_id}.mp4"
        render(args.match_id, cuts[:args.limit], out, args.height)
        print(out)


if __name__ == "__main__":
    main()
