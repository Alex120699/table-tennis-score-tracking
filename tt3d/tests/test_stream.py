"""Lector en streaming (paso 2) con el vídeo de ejemplo. Se omite si no está TT3D_SAMPLE_VIDEO."""
import os
from pathlib import Path

import numpy as np
import pytest

from tt3d.io.stream import FrameStream, nvdec_available, stream_info

VIDEO = os.environ.get("TT3D_SAMPLE_VIDEO")
pytestmark = [pytest.mark.video,
              pytest.mark.skipif(not VIDEO or not Path(VIDEO).exists(), reason="define TT3D_SAMPLE_VIDEO")]
BACKENDS = ["cv2"] + (["nvdec"] if nvdec_available() else [])


def test_info():
    i = stream_info(VIDEO)
    assert (i.width, i.height, round(i.fps)) == (3840, 2160, 60)
    assert i.transfer == "arib-std-b67"  # iPhone en HDR (HLG)


@pytest.mark.parametrize("backend", BACKENDS)
def test_indices_step_crop_and_end(backend):
    s = FrameStream(VIDEO, 480, None, step=3, scale=4, crop=(100, 50, 200, 120), backend=backend)
    got = list(s)
    assert [i for i, _ in got] == list(range(480, 496, 3)) and len(s) == len(got)
    assert all(im.shape == (120, 200, 3) and im.dtype == np.uint8 for _, im in got)


@pytest.mark.skipif(not nvdec_available(), reason="sin GPU")
def test_nvdec_seek_is_exact():
    a = dict(FrameStream(VIDEO, 0, 260, scale=4, backend="nvdec"))[250]
    b = next(iter(FrameStream(VIDEO, 250, 251, scale=4, backend="nvdec")))[1]
    assert np.array_equal(a, b)


@pytest.mark.skipif(not nvdec_available(), reason="sin GPU")
def test_nvdec_geometry_matches_opencv():
    """OpenCV no convierte HLG (colores distintos), pero la imagen debe ser la misma: se comparan bordes."""
    import cv2

    def edges(im):
        e = cv2.Laplacian(cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(float), (5, 5), 0), cv2.CV_64F)
        return (e - e.mean()) / e.std()

    a = next(iter(FrameStream(VIDEO, 300, 301, scale=4, backend="nvdec")))[1]
    b = next(iter(FrameStream(VIDEO, 300, 301, scale=4, backend="cv2")))[1]
    assert (edges(a) * edges(b)).mean() > 0.8


MATCH = os.environ.get("TT3D_MATCH_VIDEO")  # p. ej. el 4K VP9 del partido, donde NVDEC se salta el 1.er fotograma


@pytest.mark.skipif(not nvdec_available(), reason="sin GPU")
@pytest.mark.parametrize("video", [VIDEO] + ([MATCH] if MATCH and Path(MATCH).exists() else []))
@pytest.mark.parametrize("start", [0, 250])
def test_nvdec_numbering_matches_opencv(video, start):
    """El índice i de NVDEC debe ser el fotograma i del contenedor (el de OpenCV leyendo en orden): se compara
    la firma de movimiento (diferencia media entre fotogramas consecutivos) con desplazamientos de −2 a 2."""
    import cv2

    def small(im):
        return cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (240, 135), interpolation=cv2.INTER_AREA).astype(float)

    nv = dict((i, small(im)) for i, im in FrameStream(video, start, start + 200, scale=4, backend="nvdec"))
    cap = cv2.VideoCapture(video)
    ref = []
    for _ in range(start + 203):
        ok, im = cap.read()
        ref.append(small(im) if ok and len(ref) >= start - 3 else None)
    idx = sorted(nv)[1:]
    a = [np.abs(nv[i] - nv[i - 1]).mean() for i in idx]
    score = {k: np.corrcoef(a, [np.abs(ref[i + k] - ref[i + k - 1]).mean() for i in idx])[0, 1] for k in range(-2, 3)}
    assert max(score, key=score.get) == 0, score
