"""Medición por etapa: tiempo de pared y pico de memoria del proceso (RSS).

El pico se obtiene muestreando el RSS en un hilo cada 50 ms, así que puede quedarse corto con picos muy breves.
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass

import psutil


@dataclass
class StageTiming:
    stage: str
    seconds: float
    frames: int | None = None
    fps: float | None = None
    rss_start_mb: float = 0.0
    rss_peak_mb: float = 0.0
    cached: bool = False

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("seconds", "fps", "rss_start_mb", "rss_peak_mb"):
            if d[k] is not None:
                d[k] = round(d[k], 2)
        return d


class _PeakSampler(threading.Thread):
    def __init__(self, interval=0.05):
        super().__init__(daemon=True)
        self.proc = psutil.Process()
        self.interval = interval
        self.peak = self.proc.memory_info().rss
        self._halt = threading.Event()

    def run(self):
        while not self._halt.wait(self.interval):
            self.peak = max(self.peak, self.proc.memory_info().rss)

    def stop(self):
        self._halt.set()
        self.join()
        self.peak = max(self.peak, self.proc.memory_info().rss)


class Profiler:
    def __init__(self):
        self.timings: list[StageTiming] = []

    @contextmanager
    def stage(self, name: str, frames: int | None = None):
        """``with prof.stage("pose", frames=n) as t:`` — ``t.frames``/``t.cached`` se pueden fijar dentro."""
        sampler = _PeakSampler()
        rec = StageTiming(name, 0.0, frames, rss_start_mb=sampler.peak / 2**20)
        sampler.start()
        t0 = time.perf_counter()
        try:
            yield rec
        finally:
            rec.seconds = time.perf_counter() - t0
            sampler.stop()
            rec.rss_peak_mb = sampler.peak / 2**20
            if rec.frames and rec.seconds > 0 and not rec.cached:
                rec.fps = rec.frames / rec.seconds
            self.timings.append(rec)

    def as_list(self) -> list[dict]:
        return [t.as_dict() for t in self.timings]

    def table(self) -> str:
        rows = [f"{'etapa':14s} {'s':>8s} {'fotog.':>7s} {'fps':>7s} {'RSS pico MB':>12s}"]
        for t in self.timings:
            rows.append(f"{t.stage:14s} {('caché' if t.cached else f'{t.seconds:8.1f}'):>8s} "
                        f"{t.frames or '':>7} {(f'{t.fps:7.1f}' if t.fps else ''):>7s} {t.rss_peak_mb:12.0f}")
        return "\n".join(rows)
