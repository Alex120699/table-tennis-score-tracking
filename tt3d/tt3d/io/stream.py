"""Lectura de vídeo en streaming para procesar partidos completos con memoria constante.

Backends:
- ``nvdec``: PyNvVideoCodec decodifica en la GPU y entrega tensores de PyTorch sin pasar por la RAM. La
  conversión de color (BT.709 SDR, o BT.2020 HLG/PQ de los móviles en modo HDR), la reducción de resolución y
  el recorte se hacen en la GPU; solo se baja a la RAM la imagen ya reducida y recortada.
- ``cv2``: OpenCV en CPU (fallback; mucho más lento con 4K VP9 y sin conversión HDR).

Un hilo productor llena una cola acotada mientras el consumidor procesa.
"""
from __future__ import annotations

import functools
import json
import queue
import subprocess
import threading
from dataclasses import dataclass
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class StreamInfo:
    width: int
    height: int
    fps: float
    frames: int
    transfer: str  # "bt709", "arib-std-b67" (HLG), "smpte2084" (PQ)…


STANDARD_FPS = (24000 / 1001, 24.0, 25.0, 30000 / 1001, 30.0, 50.0, 60000 / 1001, 60.0, 120000 / 1001, 120.0)


@functools.lru_cache(maxsize=None)
def stream_info(video) -> StreamInfo:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,color_transfer:format=duration", "-of", "json",
                          str(video)], capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    s = d["streams"][0]
    num, den = (int(x) for x in s["r_frame_rate"].split("/"))
    fps = num / den
    # El MKV de YouTube guarda los tiempos en milisegundos y ffprobe deduce 29495/492 (59,949) en vez de 60000/1001
    # (59,940): en 9 minutos son 0,1 s de desfase. Una cadencia a menos del 0,1 % de una estándar es esa.
    std = min(STANDARD_FPS, key=lambda f: abs(f - fps))
    if abs(std - fps) / std < 1e-3:
        fps = std
    if s.get("nb_frames"):
        n = int(s["nb_frames"])
    else:  # MKV/WebM no lo guardan: estimarlo por la duración se pasa (el audio dura más); se cuentan, tarda <1 s
        cnt = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                              "stream=nb_read_packets", "-of", "csv=p=0", str(video)],
                             capture_output=True, text=True).stdout.strip().strip(",")
        n = int(cnt) if cnt.isdigit() else round(float(d["format"]["duration"]) * fps)
    return StreamInfo(int(s["width"]), int(s["height"]), fps, n, s.get("color_transfer") or "bt709")


def nvdec_available() -> bool:
    try:
        import PyNvVideoCodec  # noqa: F401
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def nvdec_lag(video: str, frames: int) -> int:
    """Fotogramas del principio que NVDEC no entrega (``frames``: los del contenedor, según ffprobe).

    Con el 4K VP9 del partido de prueba, PyNvVideoCodec se salta el primer fotograma: su índice i es el
    fotograma i+1 del contenedor (el que dan OpenCV, ffprobe y ffmpeg), y no llega al último índice. Se mide
    buscando el último fotograma que NVDEC puede dar; lo que falta se supone al principio (comprobado en ese
    vídeo comparando con la decodificación secuencial de OpenCV)."""
    import PyNvVideoCodec as nvc
    for lag in range(4):
        dec = nvc.SimpleDecoder(video, gpu_id=0, use_device_memory=True,
                                output_color_type=nvc.OutputColorType.NATIVE)
        try:
            dec.seek_to_index(frames - 1 - lag)
            if dec.get_batch_frames(1):
                return lag
        except Exception:  # «End of stream reached while seeking»
            pass
    raise RuntimeError(f"NVDEC no llega al final de {video}")


def _ffmpeg_gray(video: str, n: int, hw: bool = False) -> np.ndarray:
    """Los n primeros fotogramas en gris y a 1/8 de resolución, leídos por ffmpeg (la referencia)."""
    import subprocess
    info = stream_info(video)
    w, h = info.width // 8, info.height // 8
    cmd = ["ffmpeg", "-loglevel", "error"] + (["-hwaccel", "cuda"] if hw else []) + [
        "-i", video, "-frames:v", str(n), "-vf", f"scale={w}:{h}:flags=area", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


@functools.lru_cache(maxsize=None)
def nvdec_faithful(video: str, n: int = 120) -> bool:
    """¿Entrega PyNvVideoCodec los mismos fotogramas, en el mismo orden, que ffmpeg?

    Con algunos VP9 de YouTube (segundo partido de prueba) se salta 1 fotograma de cada 13 y repite bloques: el
    detector ve un vídeo con saltos de tiempo y la numeración se va desplazando respecto al vídeo real. Se comprueba
    emparejando los n primeros fotogramas con los de ffmpeg: tienen que salir en orden y sin huecos."""
    import PyNvVideoCodec as nvc
    import torch
    info = stream_info(video)
    n = min(n, info.frames - 4)
    ref = _ffmpeg_gray(video, n + 4)
    dec = nvc.SimpleDecoder(video, gpu_id=0, use_device_memory=True, output_color_type=nvc.OutputColorType.NATIVE)
    lag = nvdec_lag(video, info.frames)
    got = []
    while len(got) < n - lag:
        batch = dec.get_batch_frames(min(16, n - lag - len(got)))
        if not batch:
            break
        for f in batch:
            t = torch.from_dlpack(f)[:info.height]
            maxv = 65535.0 if t.dtype == torch.uint16 else 255.0
            y = torch.nn.functional.avg_pool2d(t.to(torch.int32).float()[None, None] / maxv, 8)[0, 0]
            got.append((y * 255).cpu().numpy())
    # el brillo no coincide exactamente (rango, HDR): se compara normalizando cada imagen
    def norm(a):
        a = a - a.mean(axis=(-2, -1), keepdims=True)
        return a / (a.std(axis=(-2, -1), keepdims=True) + 1e-6)
    R = norm(ref)
    idx = [int(np.argmin(np.abs(R - norm(g)[None]).mean((1, 2)))) for g in got]
    off = np.array(idx) - np.arange(lag, lag + len(idx))
    # un fotograma casi igual al vecino puede emparejarse con él (±1 suelto); un salto real desplaza todo lo que sigue
    return bool(len(off) and np.median(off[-10:]) == 0 and np.mean(off != 0) < 0.05)


class FrameStream:
    """Itera ``(índice, imagen BGR uint8)`` para los fotogramas de ``[start, stop)`` cada ``step``.

    Con ``as_tensor`` (solo ``nvdec``) la imagen es un tensor CUDA y no pasa por la RAM.
    ``scale`` ∈ {1, 2, 4} divide la resolución original. ``crop = (x, y, w, h)`` está en píxeles de la imagen
    ya reducida. ``sdr_gain`` fija el brillo al pasar HDR a SDR (1,5 reproduce el SDR que genera YouTube: error medio 7,6 niveles).
    """

    def __init__(self, video, start: int = 0, stop: int | None = None, step: int = 1, scale: int = 1,
                 crop: tuple[int, int, int, int] | None = None, backend: str = "auto", queue_size: int = 32,
                 sdr_gain: float = 1.5, as_tensor: bool = False):
        if scale not in (1, 2, 4):
            raise ValueError("scale debe ser 1, 2 o 4")
        self.video, self.start, self.step, self.scale, self.crop = str(video), start, step, scale, crop
        self.info = stream_info(video)
        self.stop = min(stop, self.info.frames) if stop is not None else self.info.frames
        if backend == "auto":  # NVDEC directo si es fiel al vídeo; si no, ffmpeg (que también decodifica en la GPU)
            backend = "cv2" if not nvdec_available() else "nvdec" if nvdec_faithful(self.video) else "ffmpeg"
        self.backend = backend
        self.queue_size, self.sdr_gain = queue_size, sdr_gain
        if as_tensor and self.backend == "cv2":
            raise ValueError("as_tensor necesita el backend nvdec o ffmpeg")
        self.as_tensor = as_tensor  # entrega tensores CUDA (H, W, 3) uint8 BGR en lugar de arrays de NumPy

    def __len__(self):
        return max(0, (self.stop - self.start + self.step - 1) // self.step)

    def __iter__(self) -> Iterator[tuple[int, np.ndarray]]:
        q: queue.Queue = queue.Queue(self.queue_size)
        halt = threading.Event()
        gen = {"nvdec": self._nvdec, "ffmpeg": self._ffmpeg}.get(self.backend, self._cv2)

        def put(item):
            while not halt.is_set():
                try:
                    q.put(item, timeout=0.2)
                    return True
                except queue.Full:
                    pass
            return False

        def produce():
            try:
                for item in gen():
                    if not put(item):
                        return
            except BaseException as e:  # se relanza en el consumidor
                put(e)
                return
            put(None)

        th = threading.Thread(target=produce, daemon=True, name="FrameStream")
        th.start()
        try:
            while True:
                item = q.get()
                if item is None:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            halt.set()
            th.join(timeout=5)

    # ------------------------------------------------------------------ backends
    def _cv2(self):
        cap = cv2.VideoCapture(self.video)
        if not cap.isOpened():
            raise FileNotFoundError(self.video)
        try:
            i = 0
            while i < self.start:  # grab es exacto (set(POS_FRAMES) no siempre lo es)
                if not cap.grab():
                    return
                i += 1
            while i < self.stop:
                if (i - self.start) % self.step:
                    if not cap.grab():
                        return
                    i += 1
                    continue
                ok, fr = cap.read()
                if not ok:
                    return
                if self.scale > 1:
                    fr = cv2.resize(fr, (fr.shape[1] // self.scale, fr.shape[0] // self.scale),
                                    interpolation=cv2.INTER_AREA)
                if self.crop:
                    x, y, w, h = self.crop
                    fr = fr[y:y + h, x:x + w]
                yield i, np.ascontiguousarray(fr)
                i += 1
        finally:
            cap.release()

    def _ffmpeg(self):
        """ffmpeg decodifica (en la GPU si puede), reduce y recorta, y entrega BGR por una tubería. Su numeración es
        la del contenedor, y la búsqueda del primer fotograma es exacta."""
        import subprocess
        info = self.info
        if info.transfer in ("arib-std-b67", "smpte2084"):
            yield from self._ffmpeg_hdr()
            return
        W, H = info.width // self.scale, info.height // self.scale
        vf = [f"scale={W}:{H}:flags=area"] if self.scale > 1 else []
        w, h = W, H
        if self.crop:
            x, y, w, h = self.crop
            vf.append(f"crop={w}:{h}:{x}:{y}")
        cmd = ["ffmpeg", "-loglevel", "error", "-hwaccel", "cuda"]
        if self.start:
            cmd += ["-ss", f"{(self.start - 0.5) / info.fps:.6f}"]
        cmd += ["-i", self.video, "-frames:v", str(self.stop - self.start), "-vf", ",".join(vf) or "null",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=w * h * 3 * 8)
        try:
            if self.as_tensor:
                import torch
            for i in range(self.start, self.stop):
                buf = proc.stdout.read(w * h * 3)
                if len(buf) < w * h * 3:
                    return
                if (i - self.start) % self.step:
                    continue
                im = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
                yield i, (torch.from_numpy(im.copy()).cuda() if self.as_tensor else im.copy())
        finally:
            proc.kill()
            proc.stdout.close()

    def _ffmpeg_hdr(self):
        """HDR con ffmpeg: ffmpeg solo decodifica y recorta a resolución completa, y entrega el YUV de 10 bits tal
        cual (P010, el mismo formato que da NVDEC); la reducción y el paso a SDR los hace ``GpuColor`` como con
        NVDEC, para que el detector vea los mismos colores lea quien lea el vídeo."""
        import subprocess
        import torch
        info, s = self.info, self.scale
        x, y, w, h = self.crop or (0, 0, info.width // s, info.height // s)
        fx, fy = x * s, y * s
        ex, ey = fx % 2, fy % 2  # el croma va a media resolución: el recorte tiene que empezar en par
        fx, fy = fx - ex, fy - ey
        fw, fh = w * s + ex, h * s + ey
        fw, fh = fw + fw % 2, fh + fh % 2
        conv = GpuColor(StreamInfo(fw, fh, info.fps, info.frames, info.transfer), s, (ex, ey, w, h), self.sdr_gain)
        cmd = ["ffmpeg", "-loglevel", "error", "-hwaccel", "cuda"]
        if self.start:
            cmd += ["-ss", f"{(self.start - 0.5) / info.fps:.6f}"]
        vf = f"crop={fw}:{fh}:{fx}:{fy}" if (fw, fh) != (info.width, info.height) else "null"
        cmd += ["-i", self.video, "-frames:v", str(self.stop - self.start), "-vf", vf,
                "-f", "rawvideo", "-pix_fmt", "p010le", "-"]
        size = fw * fh * 3  # (fh·3/2) filas de fw muestras de 2 bytes
        B = 8  # se convierten por tandas: fotograma a fotograma, Python no pasa de 24 fps (ffmpeg da ~95)
        host = torch.empty((B, fh * 3 // 2, fw), dtype=torch.uint16).pin_memory()
        views = [memoryview(host[k].numpy()).cast("B") for k in range(B)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)

        def read_into(mv) -> bool:
            got = 0
            while got < size:
                n = proc.stdout.readinto(mv[got:])
                if not n:
                    return False
                got += n
            return True

        try:
            with torch.inference_mode():
                i, done = self.start, False
                while i < self.stop and not done:
                    idx = []
                    while len(idx) < B and i < self.stop:
                        k = len(idx)
                        if not read_into(views[k]):
                            done = True
                            break
                        if (i - self.start) % self.step == 0:
                            idx.append(i)
                        i += 1
                    if not idx:
                        break
                    imgs = conv(list(host[:len(idx)].cuda()))  # copia síncrona: el búfer se reescribe enseguida
                    imgs = imgs if self.as_tensor else imgs.cpu().numpy()
                    for j, im in zip(idx, imgs):
                        yield j, im
        finally:
            proc.kill()
            proc.stdout.close()

    def _nvdec(self):
        import PyNvVideoCodec as nvc
        import torch
        dec = nvc.SimpleDecoder(self.video, gpu_id=0, use_device_memory=True,
                                output_color_type=nvc.OutputColorType.NATIVE)
        conv = GpuColor(self.info, self.scale, self.crop, self.sdr_gain)
        # índices del contenedor = índices de NVDEC + lag (los primeros ``lag`` fotogramas no se pueden leer)
        lag = nvdec_lag(self.video, self.info.frames)
        i = max(self.start, lag)
        if i - lag:
            dec.seek_to_index(i - lag)
        with torch.inference_mode():
            while i < self.stop:
                try:
                    batch = dec.get_batch_frames(min(16, self.stop - i))
                except Exception as e:  # el contenedor puede anunciar más fotogramas de los que hay
                    if "End of stream" in str(e):
                        return
                    raise
                if not batch:
                    return
                keep = [(i + k, f) for k, f in enumerate(batch) if (i + k - self.start) % self.step == 0]
                if keep:
                    imgs = conv([torch.from_dlpack(f) for _, f in keep])
                    imgs = imgs if self.as_tensor else imgs.cpu().numpy()
                    for (j, _), im in zip(keep, imgs):
                        yield j, im
                i += len(batch)


class GpuColor:
    """YUV 4:2:0 semiplanar (NV12, o P016 en 10 bits) → BGR uint8 en la GPU, reduciendo y recortando antes de
    convertir (la conversión es lo caro: se hace solo sobre los píxeles que se van a usar)."""

    def __init__(self, info: StreamInfo, scale: int, crop, gain: float):
        import torch
        self.torch, self.scale, self.crop, self.gain = torch, scale, crop, gain
        self.H = info.height
        self.hdr = info.transfer if info.transfer in ("arib-std-b67", "smpte2084") else None
        dev = "cuda"
        if self.hdr:  # YCbCr BT.2020 → R'G'B'; primarios BT.2020 → BT.709
            self.M = torch.tensor([[1, 0, 1.4746], [1, -0.16455, -0.57135], [1, 1.8814, 0]], device=dev)
            self.P = torch.tensor([[1.6605, -0.5876, -0.0728], [-0.1246, 1.1329, -0.0083],
                                   [-0.0182, -0.1006, 1.1187]], device=dev)
        else:  # BT.709
            self.M = torch.tensor([[1, 0, 1.5748], [1, -0.18733, -0.46813], [1, 1.8556, 0]], device=dev)

    def __call__(self, frames):
        torch, F = self.torch, self.torch.nn.functional
        t = torch.stack(frames)  # (B, H·3/2, W)
        maxv = 65535.0 if t.dtype == torch.uint16 else 255.0
        t = t.to(torch.int32).float() / maxv
        H, s = self.H, self.scale
        y = t[:, None, :H]
        uv = t[:, H:].reshape(t.shape[0], H // 2, -1, 2).permute(0, 3, 1, 2)  # croma a media resolución
        if s == 1:
            uv = F.interpolate(uv, scale_factor=2, mode="nearest")
        else:
            y = F.avg_pool2d(y, s)
            if s > 2:
                uv = F.avg_pool2d(uv, s // 2)
        if self.crop:
            x0, y0, w, h = self.crop
            y, uv = y[..., y0:y0 + h, x0:x0 + w], uv[..., y0:y0 + h, x0:x0 + w]
        yuv = torch.cat([(y - 16 / 255) / (219 / 255), (uv - 128 / 255) / (224 / 255)], 1)
        rgb = torch.einsum("ij,bjhw->bihw", self.M, yuv).clamp(0, 1)
        if self.hdr == "arib-std-b67":  # HLG → lineal (OETF inversa)
            a, b, c = 0.17883277, 0.28466892, 0.55991073
            lin = torch.where(rgb <= 0.5, rgb ** 2 / 3, (torch.exp((rgb - c) / a) + b) / 12)
        elif self.hdr == "smpte2084":  # PQ → lineal, 1 = 100 nit
            m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
            e = rgb.clamp(1e-6, 1) ** (1 / m2)
            lin = ((e - c1).clamp(min=0) / (c2 - c3 * e)) ** (1 / m1) * 100
        if self.hdr:
            lin = (torch.einsum("ij,bjhw->bihw", self.P, lin) * self.gain).clamp(0, 1)
            rgb = torch.where(lin < 0.0031308, 12.92 * lin, 1.055 * lin.clamp(min=1e-6) ** (1 / 2.4) - 0.055)
        bgr = (rgb.flip(1).clamp(0, 1) * 255 + 0.5).to(torch.uint8)
        return bgr.permute(0, 2, 3, 1).contiguous()
