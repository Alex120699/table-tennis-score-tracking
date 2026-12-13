import time

from tt3d.profiling import Profiler


def test_profiler_records_time_frames_and_memory():
    prof = Profiler()
    with prof.stage("a", frames=10) as t:
        time.sleep(0.12)
        blob = bytearray(50 * 2**20)  # 50 MB
        time.sleep(0.12)
    with prof.stage("b") as t2:
        t2.cached = True
    a, b = prof.timings
    assert a.seconds >= 0.2 and a.fps and a.fps < 60
    assert a.rss_peak_mb - a.rss_start_mb > 40
    assert b.cached and b.fps is None
    assert "caché" in prof.table()
    del blob
