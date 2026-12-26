import numpy as np

from tt3d.report.analysis import _fill_servers, analyze_point


def _scene(events, bounces, strokes, n=200):
    """Bola en línea recta entre eventos (basta para lados y velocidades); A en Z > 0, B en Z < 0."""
    keys = sorted([(f, p) for f, p in events] + [(f, p) for f, p in bounces])
    ball = [None] * n
    for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
        for f in range(f0, f1 + 1):
            t = (f - f0) / (f1 - f0)
            ball[f] = [round(1000 * (a + t * (c - a))) for a, c in zip(p0, p1)]
    return dict(fps=60.0, ball=ball, player_side={"A": "izq", "B": "der"}, side_z={"izq": 1.0, "der": -1.0},
                event_list=[dict(f=f, label="Golpe") for f, _ in events],
                bounce_list=[dict(f=f, p=list(p)) for f, p in bounces],
                strokes=[dict(f=f, who=w, kind=k) for f, w, k in strokes])


def _rally():
    ev = [(10, (0.2, 0.9, 1.6)), (60, (-0.3, 0.9, -1.7)), (110, (0.1, 0.9, 1.8))]
    bo = [(20, (0.2, 0.76, 0.9)), (40, (-0.3, 0.76, -0.4)), (85, (0.4, 0.76, 1.1)), (135, (-0.5, 0.76, -1.2))]
    return ev, bo


def test_point_with_serve_return_and_winner():
    ev, bo = _rally()
    S = _scene(ev, bo, [(10, "A", "derecha"), (60, "B", "revés")])
    p = analyze_point(S, dict(id=0, winner="izq", score_after=[1, 0, 0, 0], px_median=3.0))
    assert p["reliability"] == "fiable" and p["flags"] == []
    assert p["server"] == "A" and p["rally"] == 3
    assert [s["who"] for s in p["shots"]] == ["A", "B", "A"]  # el tercero, sin pala medida, por el lado de la bola
    assert p["shots"][0]["land"]["depth"] == 0.4 and p["shots"][0]["serve_own_bounce"]
    assert p["shots"][1]["land"]["lat"] == -0.4  # desde B (mira hacia +Z), X positivo queda a su izquierda
    assert p["ending"] == "ganador" and p["ending_by"] == "A"
    assert all(s["usable"] for s in p["shots"])


def test_ending_that_contradicts_the_scoreboard_is_flagged():
    ev, bo = _rally()
    S = _scene(ev, bo, [(10, "A", "derecha"), (60, "B", "revés")])
    p = analyze_point(S, dict(id=0, winner="der", score_after=[0, 0, 0, 1], px_median=3.0))
    assert "final_no_cuadra" in p["flags"] and p["ending"] is None and p["reliability"] == "parcial"


def test_trailing_hit_on_the_same_side_is_dropped_and_error_into_net():
    ev = [(10, (0.2, 0.9, 1.6)), (60, (-0.3, 0.9, -1.7)), (80, (-0.2, 0.5, -0.6))]  # el último: bola ya suelta
    bo = [(20, (0.2, 0.76, 0.9)), (40, (-0.3, 0.76, -0.4))]
    S = _scene(ev, bo, [(10, "A", "derecha"), (60, "B", "revés")])
    p = analyze_point(S, dict(id=0, winner="izq", score_after=[1, 0, 0, 0], px_median=3.0))
    assert p["rally"] == 2 and "golpe_final_descartado" in p["flags"] and p["reliability"] == "fiable"
    assert p["ending"] == "fallo_sin_bote" and p["ending_by"] == "B"


def test_unseen_serves_follow_the_two_point_rotation():
    pts = []
    for i, srv in enumerate(["A", None, "B", "B", None, "A"]):
        pts.append(dict(server=srv, flags=[], score_after=[i + 1, 0, 0, 0],
                        shots=[dict(who="A"), dict(who="B")]))
    _fill_servers(pts)
    assert [p["server"] for p in pts] == ["A", "A", "B", "B", "A", "A"]
    assert pts[1]["server_by"] == "regla" and not any(p["flags"] for p in pts)


def test_last_hit_of_the_rival_is_kept_when_the_ball_had_landed():
    """La bola bota bien en el campo de B, él la toca y sale rebotada hacia el lado de A: es un golpe de B."""
    ev, bo = _rally()
    row = dict(id=0, winner="izq", score_after=[1, 0, 0, 0], px_median=3.0)
    strokes = [(10, "A", "derecha"), (60, "B", "revés"), (110, "A", "derecha")]
    p = analyze_point(_scene(ev + [(150, (1.4, 1.2, 0.6))], bo, strokes), row)
    assert [s["who"] for s in p["shots"]] == ["A", "B", "A", "B"] and p["shots"][-1]["by"] == "resto"
    p = analyze_point(_scene(ev + [(150, (0.1, 0.78, 0.6))], bo, strokes), row)  # a ras de mesa: bola suelta
    assert [s["who"] for s in p["shots"]] == ["A", "B", "A"] and "golpe_final_descartado" in p["flags"]
