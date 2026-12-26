"""Prueba en directo: el iPhone emite por RTMP y el PC muestra el vídeo y lee el marcador.

Uso:
    .venv\\Scripts\\python.exe live_iphone.py

En el iPhone (app Larix Broadcaster u otra que emita RTMP), conexión:
    rtmp://<IP del PC>:1935/live/spinline

Teclas en la ventana:
    arrastrar con el ratón  marcar dónde está el marcador
    q  salir

Guarda la emisión tal cual en data/live/<fecha>/emision_N.mkv (una por conexion), las lecturas en marcador.csv y el
marcador actual en data/live/marcador.txt (para ponerlo en OBS como fuente de texto desde archivo).
"""

from __future__ import annotations

import argparse
import csv
import socket
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

import score_tracker as st

ROOT = Path(__file__).parent


def local_ips() -> list[str]:
    ips = set()
    for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
        ip = info[4][0]
        if ip.startswith(("192.168.", "10.")):  # red de casa/club; descarta WSL, VPN y Tailscale
            ips.add(ip)
    return sorted(ips)


class Receiver(threading.Thread):
    """Recibe la emisión con ffmpeg: guarda una copia y entrega fotogramas reducidos."""

    def __init__(self, port: int, fps: float, size: tuple[int, int], out_dir: Path) -> None:
        super().__init__(daemon=True)
        self.w, self.h = size
        self.fps = fps
        self.out_dir = out_dir
        self.connections = 0
        url = f"rtmp://0.0.0.0:{port}/live/spinline"
        vf = (f"fps={fps},scale={self.w}:{self.h}:force_original_aspect_ratio=decrease,"
              f"pad={self.w}:{self.h}:(ow-iw)/2:(oh-ih)/2")
        self.cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-fflags", "nobuffer",
                    "-flags", "low_delay", "-listen", "1", "-i", url,
                    "-map", "0", "-c", "copy", "-f", "matroska", "{record}",
                    "-map", "0:v:0", "-vf", vf, "-pix_fmt", "bgr24", "-f", "rawvideo", "pipe:1"]
        self.frame: np.ndarray | None = None
        self.frame_time = 0.0
        self.count = 0
        self.started = 0.0
        self.conn_started = 0.0
        self.conn_count = 0
        self.alive = True
        self.proc: subprocess.Popen | None = None

    def run(self) -> None:
        """Escucha, y cuando el móvil corta la emisión vuelve a escuchar (un archivo por conexión)."""
        size = self.w * self.h * 3
        while self.alive:
            record = self.out_dir / f"emision_{self.connections + 1}.mkv"
            cmd = [str(record) if a == "{record}" else a for a in self.cmd]
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=size)
            got = 0
            while True:
                buf = self.proc.stdout.read(size)
                if len(buf) < size:
                    break
                if not got:
                    self.connections += 1
                    self.started = self.started or time.time()
                    self.conn_started, self.conn_count = time.time(), 0
                    print(f"Conectado (conexion {self.connections}), grabando en {record.name}")
                got += 1
                self.frame = np.frombuffer(buf, np.uint8).reshape(self.h, self.w, 3)
                self.frame_time = time.time()
                self.count += 1
                self.conn_count += 1
            self.proc.wait()
            if got:
                print(f"Emision cortada tras {got} fotogramas. Esperando otra conexion...")
                self.frame = None
            if record.exists() and record.stat().st_size == 0:
                record.unlink()

    def stop(self) -> None:
        self.alive = False
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.stdin and self.proc.stdin.close()
            except OSError:
                pass
            self.proc.terminate()


class LiveScore(threading.Thread):
    """Lee el marcador cada ``interval`` segundos y acepta un cambio cuando se repite dos veces."""

    def __init__(self, rx: Receiver, cfg: dict, out_dir: Path, interval: float = 0.5) -> None:
        super().__init__(daemon=True)
        self.rx, self.cfg, self.interval = rx, cfg, interval
        self.roi: dict[str, int] | None = None
        self.reader = None
        self.status = "sin marcar: arrastra con el raton un recuadro sobre los numeros"
        self.score: st.Score | None = None
        self.raw = ("", 0.0)
        self.ocr_ms = 0.0
        self.csv_path = out_dir / "marcador.csv"
        self.txt_path = ROOT / "data" / "live" / "marcador.txt"
        with self.csv_path.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["hora", "segundo", "izq_puntos", "izq_juegos", "der_juegos", "der_puntos", "lectura", "confianza"])

    def run(self) -> None:
        last_board = None
        candidate = None
        while self.rx.alive:
            time.sleep(self.interval)
            frame, roi = self.rx.frame, self.roi
            if frame is None or roi is None:
                continue
            if self.reader is None:
                self.status = "cargando OCR..."
                self.reader = st.BoardReader(self.cfg)
                self.status = "leyendo"
                print("OCR cargado, leyendo el marcador")
            board = st.extract_roi(frame, roi).copy()
            if last_board is not None and not st.board_changed(last_board, board) and self.raw[1] >= 0.95:
                continue
            t0 = time.time()
            reading, self.raw = self.reader.read(board, self.score)
            self.ocr_ms = (time.time() - t0) * 1000
            last_board = board
            if reading is None or reading == self.score:
                candidate = None
                continue
            if reading != candidate:
                candidate = reading  # esperar a una segunda lectura igual
                continue
            self.score, candidate = reading, None
            self.publish(reading)

    def publish(self, s: st.Score) -> None:
        secs = time.time() - (self.rx.started or time.time())
        print(f"[{st.format_time(secs)}] marcador {s[0]} ({s[1]}) - ({s[2]}) {s[3]}   lectura '{self.raw[0]}' {self.raw[1]:.2f}")
        with self.csv_path.open("a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([datetime.now().strftime("%H:%M:%S"), f"{secs:.1f}", *s, *self.raw])
        self.txt_path.write_text(f"{s[0]}  ({s[1]})  -  ({s[2]})  {s[3]}", encoding="utf-8")


def draw(view: np.ndarray, rx: Receiver, ls: LiveScore) -> np.ndarray:
    img = view.copy()
    now = time.time()
    if ls.roi:
        r = ls.roi
        cv2.rectangle(img, (r["x"], r["y"]), (r["x"] + r["w"], r["y"] + r["h"]), (90, 255, 244), 2)
    elapsed = now - rx.conn_started if rx.conn_started else 0
    fps = rx.conn_count / elapsed if elapsed > 1 else 0
    lines = [
        f"analizando {fps:4.1f} de {rx.fps:g} fps   ultimo fotograma hace {now - rx.frame_time:4.1f} s"
        "   (la grabacion guarda todos)",
        f"marcador: {ls.status}" + (f"   ->  {ls.score[0]} ({ls.score[1]}) - ({ls.score[2]}) {ls.score[3]}" if ls.score else ""),
        f"lectura OCR: '{ls.raw[0]}' {ls.raw[1]:.2f}  ({ls.ocr_ms:.0f} ms)" if ls.reader else "",
    ]
    cv2.rectangle(img, (0, 0), (img.shape[1], 100), (10, 10, 9), -1)
    for i, text in enumerate(l for l in lines if l):
        cv2.putText(img, text, (12, 28 + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
    # Reloj del PC: graba esta ventana con el iPhone y la diferencia entre relojes es el retraso.
    clock = datetime.now().strftime("%H:%M:%S.") + f"{datetime.now().microsecond // 100000}"
    cv2.putText(img, clock, (img.shape[1] - 330, img.shape[0] - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.6,
                (90, 255, 244), 3, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=1935)
    ap.add_argument("--fps", type=float, default=10, help="fotogramas por segundo que se analizan")
    ap.add_argument("--width", type=int, default=1920)
    args = ap.parse_args()

    out_dir = ROOT / "data" / "live" / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    size = (args.width, args.width * 9 // 16)
    rx = Receiver(args.port, args.fps, size, out_dir)
    ls = LiveScore(rx, st.load_config(ROOT / "config.json"), out_dir)
    rx.start()
    ls.start()

    print("Esperando la emision del iPhone. En la app pon esta URL:")
    for ip in local_ips() or ["<IP del PC>"]:
        print(f"    rtmp://{ip}:{args.port}/live/spinline")
    print(f"Grabando en {out_dir}")

    win = "Spinline en directo  (arrastra sobre el marcador, q: salir)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    drag = {}

    def on_mouse(event, x, y, flags, _):
        # Arrastrar con el ratón marca el marcador; el vídeo sigue corriendo mientras tanto.
        if event == cv2.EVENT_LBUTTONDOWN:
            drag.clear()
            drag.update(x0=x, y0=y, x1=x, y1=y)
        elif event == cv2.EVENT_MOUSEMOVE and drag and flags & cv2.EVENT_FLAG_LBUTTON:
            drag.update(x1=x, y1=y)
        elif event == cv2.EVENT_LBUTTONUP and drag:
            x0, x1 = sorted((drag["x0"], x)); y0, y1 = sorted((drag["y0"], y))
            drag.clear()
            if x1 - x0 > 5 and y1 - y0 > 5:
                ls.roi = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
                ls.score = None
                print(f"Marcador marcado en {ls.roi}")

    cv2.setMouseCallback(win, on_mouse)
    waiting = np.full((size[1], size[0], 3), 10, np.uint8)
    cv2.putText(waiting, "Esperando al iPhone...", (60, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 2,
                (90, 255, 244), 3, cv2.LINE_AA)
    while True:
        frame = rx.frame
        img = draw(frame if frame is not None else waiting, rx, ls)
        if drag:
            cv2.rectangle(img, (drag["x0"], drag["y0"]), (drag["x1"], drag["y1"]), (255, 140, 124), 2)
        cv2.imshow(win, img)
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    rx.stop()
    cv2.destroyAllWindows()
    print(f"Fotogramas recibidos: {rx.count}. Archivos en {out_dir}")


if __name__ == "__main__":
    main()
