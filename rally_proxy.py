"""Copias ligeras (640x360, 30 fps, con sonido) de los partidos en ``data/rally/proxy/<id>.mp4``.

    .venv\\Scripts\\python.exe rally_proxy.py          # todos los que falten
    .venv\\Scripts\\python.exe rally_proxy.py 17 18

Las usan la red que separa los puntos (``rally.py``) y la pantalla para corregir los cortes.
"""

import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import rally_audio

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "rally" / "proxy"


def add_sound(match_id: int, video: str, out: Path) -> str:
    """Le pone a la copia el sonido del partido, si hay algún vídeo en disco que lo tenga."""
    if rally_audio.source(-1, str(out)):
        return ", con sonido"
    sound = rally_audio.source(match_id, video)
    if sound is None:
        return ", sin sonido"
    tmp = out.with_suffix(".tmp.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(out), "-i", str(sound), "-map", "0:v:0", "-map", "1:a:0",
                    "-c:v", "copy", "-c:a", "aac", "-ac", "1", "-b:a", "96k", "-movflags", "+faststart", str(tmp)],
                   check=True)
    tmp.replace(out)
    return ", con sonido"


def make(match_id: int, video: str) -> str:
    out = OUT / f"{match_id}.mp4"
    if out.exists():
        return f"{match_id}: ya estaba" + add_sound(match_id, video, out)
    tmp = out.with_suffix(".tmp.mp4")
    # un fotograma clave cada medio segundo: la pantalla de corrección salta sin esperas
    res = subprocess.run(["ffmpeg", "-v", "error", "-y", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-i", video, "-map", "0:v:0",
                          "-vf", "fps=30,scale_cuda=640:360:format=yuv420p", "-c:v", "h264_nvenc", "-preset", "p4",
                          "-cq", "28", "-b:v", "0", "-g", "15",
                          "-movflags", "+faststart", str(tmp)], capture_output=True, text=True)
    if res.returncode:
        tmp.unlink(missing_ok=True)
        return f"{match_id}: ERROR {res.stderr[-300:]}"
    tmp.replace(out)
    return f"{match_id}: {out.stat().st_size / 1e6:.0f} MB" + add_sound(match_id, video, out)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    wanted = {int(a) for a in sys.argv[1:]}
    con = sqlite3.connect(ROOT / "data" / "matches.db")
    rows = [(i, v) for i, v in con.execute("SELECT id, video_path FROM matches") if v and Path(v).is_file()
            and (not wanted or i in wanted)]
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(lambda r: make(*r), rows):
            print(line, flush=True)
