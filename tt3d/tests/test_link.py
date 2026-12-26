"""Seguimiento de la bola a partir de detecciones sintéticas: tramos, cadenas y descarte de lo que está quieto."""
from tt3d.ball.link import as_detections, link


def _flight(f0, n, x0, y0, vx, vy, g=0.6):
    return {f0 + k: [x0 + vx * k, y0 + vy * k + 0.5 * g * k * k] for k in range(n)}


def test_rally_with_bounce_and_hit_is_one_chain_and_logo_is_dropped():
    det = {}
    seg = [_flight(100, 15, 600, 400, 18, -6),  # golpe
           _flight(118, 15, 600 + 18 * 17, 500, 18, -8),  # tras el bote (3 fotogramas perdidos)
           _flight(135, 20, 1100, 420, -20, -5)]  # devolución
    for s in seg:
        for f, (x, y) in s.items():
            det.setdefault(f, []).append([x, y, 0.8])
    for f in range(90, 160):  # logotipo casi quieto en la camiseta
        det.setdefault(f, []).append([900 + 0.3 * (f % 4), 600, 0.9])
    chains = link(det, 90, 160)
    main = chains[0]
    assert set(main.frames) >= set(seg[0]) | set(seg[2]) and len(main.frames) >= 45
    flat = as_detections(chains)
    assert all(abs(v[0][1] - 600) > 5 for v in flat.values())  # el logotipo (y = 600) no sale


def test_low_scores_are_ignored():
    det = {f: [[p[0], p[1], 0.05]] for f, p in _flight(0, 30, 500, 400, 15, -5).items()}
    assert link(det, 0, 30) == []


def test_static_false_detection_is_dropped():
    """Un objeto blanco y quieto detectado en casi todos los fotogramas no entra en la cadena ni la rompe."""
    from tt3d.ball.link import drop_static, link

    det = {}
    for f in range(100, 200):  # la bola cruza la imagen y pasa junto al objeto fijo
        det[f] = [[400 + 6.0 * (f - 100), 600 - 0.02 * (f - 150) ** 2, 0.8]]
        if f % 2:
            det[f].append([640.0 + (f % 3) * 0.5, 592.0, 0.9])
    clean = drop_static(det, 100, 199)
    assert all(abs(p[0] - 640) > 3 or abs(p[1] - 592) > 3 or abs(400 + 6.0 * (f - 100) - p[0]) < 1
               for f, v in clean.items() for p in v)
    ch = link(det, 100, 199)[0]
    assert len(ch.frames) >= 95
    assert max(abs(v[0] - (400 + 6.0 * (f - 100))) for f, v in ch.frames.items()) < 1.0


def test_whole_joins_the_pieces_next_to_the_main_chain():
    from tt3d.ball.link import Chain, whole
    piece = lambda a, b, w: Chain({f: [f, 0, 1.0] for f in range(a, b)}, w)
    m = whole([piece(100, 200, 90), piece(40, 80, 30), piece(300, 320, 10), piece(150, 160, 8)])
    assert (m.start, m.end) == (40, 199) and len(m.frames) == 140  # ni el lejano ni el que se solapa
