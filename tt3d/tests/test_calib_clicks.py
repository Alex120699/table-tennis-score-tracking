"""Los 6 clics de la mesa, en cualquier orden de esquinas y de postes, dan la misma cámara."""
import itertools

import numpy as np
import pytest

from tt3d.calib.table import check_table_clicks

# clics reales de los dos partidos de prueba (px del 4K), en el orden de TABLE_CLICK_WORLD
MATCHES = [
    [[1317.1, 1285.3], [2024.4, 1440.5], [3153, 1198.8], [2445.7, 1123.4], [1911.3, 1105.7], [2785, 1209.9]],
    [[1065, 1314], [1408.5, 1504], [3128, 1337.5], [2480, 1218], [1824, 1173], [2478, 1309]],
]


@pytest.mark.parametrize("pts", MATCHES)
def test_any_click_order_recovers_the_same_table(pts):
    ref = check_table_clicks(pts)
    assert ref["mean_error_px"] < 5
    assert np.allclose(ref["points"], pts, atol=0.01)  # el orden canónico es el que ya usábamos
    for perm in list(itertools.permutations(range(4)))[::5]:
        for net in ((4, 5), (5, 4)):
            got = check_table_clicks([pts[i] for i in (*perm, *net)])
            assert np.allclose(got["points"], pts, atol=0.01)
            assert abs(got["mean_error_px"] - ref["mean_error_px"]) < 0.01


def test_half_resolution_clicks_give_half_the_error_and_a_bad_click_shows():
    pts = np.array(MATCHES[1])
    full, half = check_table_clicks(pts.tolist()), check_table_clicks((pts / 2).tolist(), 1920, 1080)
    assert abs(half["mean_error_px"] * 2 - full["mean_error_px"]) < 0.5
    bad = pts.copy()
    bad[2, 0] += 300
    assert check_table_clicks(bad.tolist())["mean_error_px"] > 30
