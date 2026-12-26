import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tt3d.lift.net import LiftNet, features_table, load, save
from tt3d.lift.synth import SynthCfg, rally
from tt3d.lift.universal import H, W, cameras


def test_cameras_see_the_whole_table_from_every_side():
    c = cameras(60)
    assert (c["table"] >= 0).all() and (c["table"] <= [W / 2, H / 2]).all()
    # con la cámara a un lado o al otro, las esquinas se ven en los dos órdenes
    assert 5 < (c["table"][:, 0, 0] < c["table"][:, 1, 0]).sum() < 55


def test_features_do_not_depend_on_zoom_or_framing():
    rng = np.random.default_rng(0)
    uv, table, vis = rng.uniform(0, 900, (20, 2)).astype(np.float32), rng.uniform(100, 800, (6, 2)), np.ones(20, bool)
    vis[5:8] = False
    a, b = features_table(uv, vis, table), features_table(uv * 1.7 + 40, vis, table * 1.7 + 40)
    assert a.shape == (20, 17) and np.allclose(a, b, atol=1e-4) and (a[5:8, :5] == 0).all()


def test_save_and_load_keep_the_shape(tmp_path):
    net = LiftNet(d=32, layers=1, heads=8, n_feat=17).eval()
    save(net, tmp_path / "n.pt")
    again, x = load(tmp_path / "n.pt", "cpu"), torch.zeros(1, 9, 17)
    assert torch.allclose(net(x)[0], again(x)[0])


def test_tails_keep_events_inside_the_path():
    rng = np.random.default_rng(3)
    done = [r for r in (rally(SynthCfg(tails=True), rng) for _ in range(40)) if r]  # alguna no sale y se descarta
    assert len(done) > 20
    for path, events, _ in done:
        assert np.isfinite(path).all() and all(0 <= i < len(path) for i, _ in events)
