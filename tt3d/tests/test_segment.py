"""Segmentación en puntos (paso 2) sin vídeo: marcador, rachas de cruces y audio sintéticos."""
import numpy as np

from tt3d.segment.audio import pick_onsets, HOP, SR
from tt3d.segment.points import SegCfg, crossings, segment_points
from tt3d.segment.score import ScoreChange, point_ends

FPS = 60.0


def _ch(t, s, label=""):
    return ScoreChange(t, tuple(s), label)


def test_point_ends_points_games_and_board_rotation():
    ch = [_ch(0, (0, 0, 0, 0)), _ch(10, (0, 0, 0, 1)), _ch(20, (1, 0, 0, 1)),
          _ch(30, (6, 0, 0, 10)), _ch(40, (0, 1, 0, 0)),  # gana la derecha 11-6 y el árbitro gira el marcador
          _ch(50, (10, 1, 0, 8)), _ch(60, (0, 0, 2, 0)),  # gana la izquierda y se gira
          _ch(70, (3, 0, 2, 7))]  # salto imposible (lecturas perdidas)
    ends, odd = point_ends(ch)
    assert [(e.t, e.winner, e.game_end) for e in ends] == [
        (10, "der", False), (20, "izq", False), (40, "der", True), (60, "izq", True)]
    assert [o.t for o in odd] == [30, 50, 70]


def test_crossings_need_horizontal_span():
    tracks = [{100: [600, 500], 110: [800, 480]}, {200: [700, 500], 210: [720, 400]}]
    assert crossings(tracks, 120) == [(100, 110)]


def _cross(*spans_s):
    return [(int(a * FPS), int(b * FPS)) for a, b in spans_s]


def test_segment_without_score_uses_clusters():
    cross = _cross((5, 5.5), (6, 6.4), (7, 7.5), (20, 20.3), (30, 30.4), (31, 31.5), (32.5, 33))
    pts = segment_points(cross, FPS, 60 * 60, SegCfg())
    assert [(p.t_start, p.t_end, p.crossings) for p in pts] == [(4.2, 8.0, 3), (29.2, 33.5, 3)]


def test_segment_with_score_picks_last_rally_before_each_change():
    cross = _cross((3, 3.5), (4, 4.5), (5, 5.5),  # punto 1
                   (9, 9.3),  # bola devuelta al que saca (suelta)
                   (14, 14.5), (15, 15.5),  # punto 2
                   )
    ends, _ = point_ends([_ch(0, (0, 0, 0, 0)), _ch(10, (1, 0, 0, 0)), _ch(18, (1, 0, 0, 1)),
                          _ch(25, (2, 0, 0, 1))])
    pts = segment_points(cross, FPS, 60 * 60, SegCfg(), ends)
    assert [(p.t_start, p.t_end, p.winner) for p in pts[:2]] == [(2.2, 6.0, "izq"), (13.2, 16.0, "der")]
    assert pts[2].flags == ["sin_cruces"]


def test_audio_refines_the_end():
    class Ons:
        times = np.array([5.6, 6.2, 6.9])
        strength = np.array([20.0, 15.0, 3.0])
    pts = segment_points(_cross((3, 3.5), (4, 4.5), (5, 5.5)), FPS, 3600, SegCfg(), None, Ons)
    assert pts[0].t_end == 6.7  # último transitorio fuerte (6,2 s) + 0,5 s


def test_onset_picking_finds_clicks_in_noise():
    rng = np.random.default_rng(0)
    flux = np.abs(rng.normal(0, 1, int(10 * SR / HOP)))
    hop_s = HOP / SR
    clicks = [1.0, 1.7, 2.4, 6.0]
    for t in clicks:
        flux[int(t / hop_s)] += 40
    o = pick_onsets(flux, k=12)
    assert len(o.times) == len(clicks)
    assert np.allclose(o.times, clicks, atol=hop_s)
