"""Detector de bola (paso 3) sin vídeo: codificación del objetivo, decodificación de máximos y métricas."""
import json

import cv2
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tt3d.ball.dataset import CROP, BallDataset, focal_loss, tracks_to_labels  # noqa: E402
from tt3d.ball.labeler import score  # noqa: E402
from tt3d.ball.net import STRIDE, BallNet, peaks  # noqa: E402


def test_tracks_to_labels_keeps_crossings_and_short_tracks_as_negatives():
    long = {f: [600 + 20 * (f - 10), 500] for f in range(10, 20)}  # 180 px
    short = {f: [800 + (f - 30), 400] for f in range(30, 38)}  # 7 px: logotipo
    mid = {f: [900 + 10 * (f - 50), 400] for f in range(50, 60)}  # 90 px: dudosa, no se usa
    pos, neg = tracks_to_labels([long, short, mid])
    assert sorted(pos) == list(range(10, 20)) and sorted(neg) == list(range(30, 38))


@pytest.fixture
def tiny_ds(tmp_path):
    fr = tmp_path / "frames"
    fr.mkdir()
    rng = np.random.default_rng(0)
    for f in range(9, 13):
        im = (rng.random((360, 400, 3)) * 60).astype(np.uint8)
        cv2.circle(im, (200 + 3 * f, 150), 4, (255, 255, 255), -1)
        cv2.imwrite(str(fr / f"{f}.jpg"), im)
    lab = dict(zone=[0, 0, 400, 360], split_frame=0, pos={"10": [230.0, 150.0]}, neg={"11": [[50.0, 60.0]]})
    (tmp_path / "labels.json").write_text(json.dumps(lab))
    return tmp_path


def test_target_decodes_back_to_the_label(tiny_ds):
    ds = BallDataset(tiny_ds, train=False)
    x, hm, off, has, mask = ds[0]
    assert x.shape == (9, CROP, CROP) and hm.shape == (CROP // STRIDE,) * 2 and has == 1 and mask.all()
    # una salida "perfecta": logit alto en la celda del centro y el desplazamiento objetivo
    out = torch.full((1, 3, CROP // STRIDE, CROP // STRIDE), -10.0)
    ix, iy = int(off[2]), int(off[3])
    out[0, 0, iy, ix], out[0, 1, iy, ix], out[0, 2, iy, ix] = 10, off[0], off[1]
    (px, py, s), = peaks(out)[0]
    assert s > 0.99 and hm.max() == 1
    # la posición decodificada es la etiqueta dentro del recorte: la bola blanca pintada está ahí
    assert x[3:6, round(py), round(px)].min() > 0.9


def test_negative_only_frame_masks_loss_outside_the_false_positive(tiny_ds):
    ds = BallDataset(tiny_ds, train=False)
    _, hm, _, has, mask = ds[1]
    assert has == 0 and hm.max() == 0
    assert 0 < mask.mean() < 0.2  # solo una ventana alrededor del falso positivo


def test_focal_loss_prefers_the_right_peak():
    hm = torch.zeros(1, 8, 8)
    hm[0, 3, 4] = 1
    good = torch.full((1, 8, 8), -6.0)
    good[0, 3, 4] = 6
    bad = torch.full((1, 8, 8), -6.0)
    bad[0, 6, 1] = 6
    m = torch.ones(1, 8, 8)
    assert focal_loss(good, hm, m) < 0.1 < focal_loss(bad, hm, m)


def test_net_shapes_and_stride():
    out = BallNet()(torch.rand(2, 9, 64, 96))
    assert out.shape == (2, 3, 64 // STRIDE, 96 // STRIDE)


def test_score_against_manual_labels():
    zone = [100, 50, 400, 300]
    labels = {"1": [10, 10], "2": [20, 20], "3": None, "4": [30, 30], "5": None}
    det = {1: [[111, 61, 0.9]],  # acierto (1,4 px)
           2: [[200, 200, 0.8]],  # lejos: FP y FN
           3: [[300, 100, 0.6]],  # sin bola: FP
           4: [[130, 80, 0.1]],  # por debajo del umbral: FN
           5: []}
    r = score(labels, det, zone, thr=0.3)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 2, 2)
    assert r["recall"] == round(1 / 3, 4) and r["precision"] == round(1 / 3, 4)


def test_static_detections_are_logos_not_balls():
    from tt3d.ball.dataset import static_detections
    det = {f: [[500 + (f % 2), 300], [100 + 15 * f, 200]] for f in range(30)}  # logo quieto + bola que se mueve
    det.update({f: [[800, 100]] for f in range(40, 45)})  # quieto, pero poco tiempo
    st = static_detections(det)
    assert sorted(st) == list(range(30)) and all(st[f] == [(500 + (f % 2), 300)] for f in st)
