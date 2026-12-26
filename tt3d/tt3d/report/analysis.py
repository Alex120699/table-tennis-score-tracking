"""Análisis del partido a partir de las escenas 3D (``points/<id>/scene.json``) y del marcador.

Por punto: quién saca, cada golpe (quién, derecha/revés, velocidad, altura sobre la red, dónde bota), cómo acaba y
**avisos de fiabilidad** (reglas del juego, saltos de la bola, final que no cuadra con el marcador…). Las
estadísticas del partido solo usan lo que cada punto reconstruye bien: un golpe cuenta si su propio tramo es
coherente; el desenlace, solo si cuadra con el marcador.

Coordenadas (SPEC §2): X a lo ancho (±0,7625), Z a lo largo (±1,37; la red en Z = 0), Y hacia arriba (tablero
0,76). Las posiciones de bote se dan **desde el que golpea**: ``depth`` = distancia a la red en el campo contrario,
``lat`` = hacia su derecha (+) o su izquierda (−).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

HALF_W, HALF_L, TABLE_Y, NET_Y = 0.7625, 1.37, 0.76, 0.9125
MARGIN = 0.04  # m: tolerancia del bote respecto al borde de la mesa
V_JUMP = 30.0  # m/s entre fotogramas seguidos: por encima no es un vuelo
SHORT, LONG = 0.55, 0.95  # m desde la red: saque/bola corta, media, larga


def _ball(S):
    return [None if x is None else np.asarray(x, float) / 1000 for x in S["ball"]]


def _near(b, f, r=3):
    """Posición de la bola en f o en el fotograma con bola más cercano (± r)."""
    for d in range(r + 1):
        for g in (f + d, f - d):
            if 0 <= g < len(b) and b[g] is not None:
                return b[g]
    return None


def _speed_after(b, f, fps, n=5):
    v = [np.linalg.norm(b[i + 1] - b[i]) * fps for i in range(f + 1, min(f + 1 + n, len(b) - 1))
         if b[i] is not None and b[i + 1] is not None]
    v = [x for x in v if x < V_JUMP]
    return round(float(np.median(v)), 1) if v else None


def _net_clearance(b, f0, f1):
    """Altura sobre la red (m) al cruzar Z = 0 entre f0 y f1; None si no cruza con bola a los dos lados."""
    for i in range(f0, min(f1, len(b) - 1)):
        p, q = b[i], b[i + 1]
        if p is None or q is None or p[2] * q[2] > 0 or p[2] == q[2]:
            continue
        t = -p[2] / (q[2] - p[2])
        return round(float(p[1] + t * (q[1] - p[1]) - NET_Y), 3)
    return None


def _kind(S, who, f, st):
    """Derecha, revés o None. Con la red del esqueleto vale para cualquier golpe, también sin pala medida."""
    if "stroke_side" in S:
        return S["stroke_side"].get(who, {}).get(str(f))
    return None if st is None else st["kind"]


def _returned(ev, i0, i1, zs, b) -> bool:
    """La bola del golpe ``i0`` (de quien juega en el signo ``zs``) botó una vez, dentro y en el campo contrario, y en
    ``i1`` cambia de rumbo en alto: la ha tocado el rival, aunque la bola salga mal y parezca seguir en el otro lado."""
    mid = ev[i0 + 1:i1]
    far = [x for x in mid if x["k"] == "b" and np.sign(x["p"][2]) == -zs]
    pos = _near(b, ev[i1]["f"])
    return bool(len(far) == 1 and mid[-1] is far[0] and pos is not None and pos[1] > TABLE_Y + 0.15
                and abs(far[0]["p"][0]) <= HALF_W + MARGIN and abs(far[0]["p"][2]) <= HALF_L + MARGIN)


def analyze_point(S: dict, row: dict) -> dict:
    """S: scene.json; row: fila del punto (``winner`` = lado 'izq'/'der', ``score_after``)."""
    fps = S.get("fps", 60.0)
    b = _ball(S)
    side_of = S.get("player_side") or {}  # {'A': 'izq', 'B': 'der'}
    sz = S.get("side_z") or {"izq": 1.0, "der": -1.0}
    zsign = {k: float(np.sign(sz[v])) for k, v in side_of.items()}  # signo de Z del campo de cada jugador
    by_sign = {v: k for k, v in zsign.items()}
    winner = next((k for k, v in side_of.items() if v == row.get("winner")), None)
    strokes = {s["f"]: s for s in S.get("strokes") or []}
    ev = sorted([dict(f=e["f"], k="G" if e["label"].startswith("Golpe") else "R") for e in S.get("event_list") or []]
                + [dict(f=x["f"], k="b", p=x["p"]) for x in S.get("bounce_list") or []], key=lambda e: e["f"])
    flags = []
    hits = [i for i, e in enumerate(ev) if e["k"] == "G"]
    shots = []
    prev = None
    attr = []
    for i in hits:  # quién da cada golpe: la pala medida; si no, el lado de la mesa donde está la bola
        e = ev[i]
        st = next((strokes[f] for f in strokes if abs(f - e["f"]) <= 3), None)
        pos = _near(b, e["f"])
        who, src = None, None
        if st is not None:
            who, src = st["who"], "pala"
        elif pos is not None and abs(pos[2]) > 0.3 and np.sign(pos[2]) in by_sign:
            who, src = by_sign[float(np.sign(pos[2]))], "lado"
        elif prev is not None:
            who, src = next((k for k in zsign if k != prev), None), "alterno"
        attr.append((st, who, src))
        prev = who
    # «golpes» finales sin pala medida y del mismo lado que el anterior: la bola ya suelta (suelo, red, la mano
    # que la recoge), no un golpe
    while len(hits) > 1 and attr[-1][0] is None and attr[-1][1] == attr[-2][1]:
        prev = attr[-2][1]
        if prev in zsign and _returned(ev, hits[-2], hits[-1], zsign[prev], b):
            attr[-1] = (None, next((k for k in zsign if k != prev), None), "resto")
            break
        ev = [x for j, x in enumerate(ev) if j != hits[-1]]
        hits.pop()
        attr.pop()
        if "golpe_final_descartado" not in flags:
            flags.append("golpe_final_descartado")
    hits = [i for i, e in enumerate(ev) if e["k"] == "G"]
    for n, i in enumerate(hits):
        e = ev[i]
        nxt = ev[hits[n + 1]]["f"] if n + 1 < len(hits) else len(b) - 1
        st, who, src = attr[n]
        after = [x for x in ev[i + 1:] if x["f"] <= nxt and x["k"] != "G"]
        bn = [x for x in after if x["k"] == "b"]
        net = any(x["k"] == "R" for x in after)
        sh = dict(f=e["f"], n=n + 1, who=who, by=src, serve=n == 0, kind=_kind(S, who, e["f"], st),
                  speed=_speed_after(b, e["f"], fps), net_touch=net,
                  clearance=_net_clearance(b, e["f"], nxt), land=None, valid=None)
        if who is not None:
            s = zsign[who]
            if n == 0:  # saque: bote en campo propio y luego en el contrario
                own = bool(bn and np.sign(bn[0]["p"][2]) == s)
                tgt = bn[1] if own and len(bn) > 1 else (bn[0] if bn and not own else None)
                sh["serve_own_bounce"] = own
            else:
                tgt = bn[0] if bn else None
            if tgt is not None:
                x, _, z = tgt["p"]
                inside = abs(x) <= HALF_W + MARGIN and abs(z) <= HALF_L + MARGIN
                opp = np.sign(z) == -s
                sh["land"] = dict(f=tgt["f"], depth=round(float(abs(z)), 3), lat=round(float(x * s), 3),
                                  opp_side=bool(opp), inside=bool(inside))
                sh["valid"] = bool(opp and inside and (n > 0 or sh["serve_own_bounce"]))
            else:
                sh["valid"] = False
        shots.append(sh)
    # ---- avisos de fiabilidad
    kinds = "".join(e["k"] for e in ev)
    if not hits:
        flags.append("sin_golpes")
    elif kinds[:1] != "G" or not shots[0].get("serve_own_bounce"):
        flags.append("saque_no_visto")
    if "GG" in kinds.replace("R", ""):
        flags.append("golpes_sin_bote")
    if "RR" in kinds:
        flags.append("red_repetida")
    whos = [s["who"] for s in shots]
    if any(a is not None and a == c for a, c in zip(whos, whos[1:])):
        flags.append("mismo_jugador_dos_golpes")
    if any(s["land"] and not s["land"]["inside"] for s in shots[:-1]):
        flags.append("bote_fuera_y_sigue")
    jumps = sum(1 for i in range(1, len(b)) if b[i] is not None and b[i - 1] is not None
                and np.linalg.norm(b[i] - b[i - 1]) * fps > V_JUMP)
    if jumps > 2:
        flags.append("saltos_de_bola")
    if row.get("px_median", 0) > 8:
        flags.append("reproyeccion_alta")
    # ---- desenlace: el último golpe, si entra gana quien lo dio (el rival no llega); si no, pierde
    ending, end_ok = None, None
    if shots and shots[-1]["who"] is not None and winner is not None:
        last = shots[-1]
        good = bool(last["valid"])
        end_ok = (last["who"] == winner) == good
        if end_ok:
            if good:
                ending = "saque_directo" if last["serve"] else "ganador"
            elif last["net_touch"] or (last["clearance"] is not None and last["clearance"] < 0):
                ending = "fallo_red"
            elif last["land"] is not None:
                ending = "fallo_fuera"
            else:
                ending = "fallo_sin_bote"  # a la red o fuera: la bola no llega a botar en la mesa
            if last["serve"] and not good:
                ending = "saque_fallado"
        else:
            flags.append("final_no_cuadra")
    else:
        flags.append("final_desconocido")
    severe = {"sin_golpes", "golpes_sin_bote", "red_repetida", "mismo_jugador_dos_golpes", "bote_fuera_y_sigue",
              "saltos_de_bola", "reproyeccion_alta"}
    minor = {"golpe_final_descartado"}
    level = "dudoso" if severe & set(flags) else ("parcial" if set(flags) - minor else "fiable")
    # un golpe sirve para las estadísticas si se sabe quién lo dio y su tramo es coherente
    for n, s in enumerate(shots):
        s["usable"] = bool(s["who"] is not None and s["land"] is not None and s["land"]["opp_side"]
                           and s["land"]["inside"] and (n == 0 or whos[n - 1] != s["who"]))
    return dict(id=row["id"], winner=winner, server=shots[0]["who"] if shots and "saque_no_visto" not in flags else None,
                score_after=row.get("score_after"), events=kinds, rally=len(shots), shots=shots, ending=ending,
                ending_by=shots[-1]["who"] if ending else None, flags=flags, reliability=level,
                seconds=round(len(b) / fps, 2))


def _fill_servers(points: list) -> None:
    """Quién saca en los puntos sin saque visto: el saque cambia cada 2 puntos (cada punto desde 10-10), así que
    dentro de un juego basta un saque visto para conocer los demás. ``server_by``: 'visto' o 'regla'."""
    # los puntos que cierran un juego llevan el marcador ya girado: se agrupan por orden
    seq, cur, last = [], [], None
    for p in points:
        sa = p.get("score_after") or [0, 0, 0, 0]
        key = (sa[1], sa[2])
        if last is not None and key != last and cur:
            cur.append(p)  # el punto que cambia los juegos es el último del juego anterior
            seq.append(cur)
            cur = []
        else:
            cur.append(p)
        last = key
    if cur:
        seq.append(cur)
    for game in seq:
        def turn(i):  # índice del turno de saque del punto i del juego
            return i // 2 if i < 20 else 10 + (i - 20)
        players = sorted({s["who"] for p in game for s in p["shots"] if s["who"]})
        if len(players) != 2:
            continue
        votes = Counter()
        for i, p in enumerate(game):
            if p["server"]:
                first = p["server"] if turn(i) % 2 == 0 else next(k for k in players if k != p["server"])
                votes[first] += 1
        if not votes:
            continue
        first = votes.most_common(1)[0][0]
        other = next(k for k in players if k != first)
        for i, p in enumerate(game):
            exp = first if turn(i) % 2 == 0 else other
            if p["server"] is None:
                p["server"], p["server_by"] = exp, "regla"
            else:
                p["server_by"] = "visto"
                if p["server"] != exp:
                    p["flags"].append("saque_fuera_de_turno")


def _zone(depth):
    return "corto" if depth < SHORT else ("medio" if depth < LONG else "largo")


def _num(v, nd=1):
    return None if not v else round(float(np.median(v)), nd)


def match_stats(points: list, info: dict) -> dict:
    out = {}
    for k in sorted(info):
        opp = next((x for x in info if x != k), None)
        mine = [s for p in points for s in p["shots"] if s["who"] == k]
        use = [s for s in mine if s["usable"]]
        serves = [s for s in use if s["serve"]]
        rally = [s for s in use if not s["serve"]]
        served = [p for p in points if p["server"] == k]
        recv = [p for p in points if p["server"] == opp]
        ends = Counter(p["ending"] for p in points if p["ending"] and p["ending_by"] == k)
        by_len = {}
        for name, lo, hi in (("1-3", 1, 3), ("4-6", 4, 6), ("7+", 7, 99)):
            ps = [p for p in points if lo <= p["rally"] <= hi and p["reliability"] != "dudoso"]
            by_len[name] = dict(n=len(ps), won=sum(p["winner"] == k for p in ps))
        kinds = {}
        for kind in ("derecha", "revés"):
            ss = [s for s in mine if s["kind"] == kind]
            sp = [s["speed"] for s in ss if s["speed"]]
            kinds[kind] = dict(n=len(ss), speed_median=_num(sp), speed_max=round(max(sp), 1) if sp else None,
                               in_pct=round(100 * np.mean([bool(s["valid"]) for s in ss])) if ss else None)
        sp = [s["speed"] for s in mine if s["speed"] and not s["serve"]]
        out[k] = dict(
            name=info[k].get("name", k), color=info[k].get("color"), hand=info[k].get("hand"),
            points_won=sum(p["winner"] == k for p in points), points=len(points),
            serve=dict(n=len(served), won=sum(p["winner"] == k for p in served)),
            receive=dict(n=len(recv), won=sum(p["winner"] == k for p in recv)),
            by_rally_length=by_len, endings=dict(ends), strokes=kinds,
            shots=len(mine), shots_usable=len(use),
            speed_median=_num(sp), speed_max=round(max(sp), 1) if sp else None,
            clearance_median_cm=_num([100 * s["clearance"] for s in rally if s["clearance"] is not None and
                                      0 <= s["clearance"] < 0.8], 0),
            serve_zones=dict(Counter(_zone(s["land"]["depth"]) for s in serves)),
            rally_zones=dict(Counter(_zone(s["land"]["depth"]) for s in rally)),
            serve_landings=[[s["land"]["lat"], s["land"]["depth"]] for s in serves],
            rally_landings=[[s["land"]["lat"], s["land"]["depth"], s["kind"]] for s in rally],
        )
    return out


def analyze_match(run_dir) -> dict:
    run_dir = Path(run_dir)
    rows = json.loads((run_dir / "match3d.json").read_text(encoding="utf-8"))["points"]
    points, info = [], {}
    for row in rows:
        f = run_dir / "points" / str(row["id"]) / "scene.json"
        if row.get("status") != "ok" or not f.exists():
            continue
        S = json.loads(f.read_text(encoding="utf-8"))
        info = S.get("player_info") or info
        points.append(analyze_point(S, row))
    _fill_servers(points)
    rel = Counter(p["reliability"] for p in points)
    res = dict(players=match_stats(points, info), reliability=dict(rel),
               flags=dict(Counter(f for p in points for f in p["flags"])), points=points,
               zones=dict(short=SHORT, long=LONG))
    txt = json.dumps(res, ensure_ascii=False, separators=(",", ":"), default=lambda o: o.item())
    (run_dir / "analysis.json").write_text(txt, encoding="utf-8")
    (run_dir / "points" / "analysis.json").write_text(txt, encoding="utf-8")  # junto al visor de puntos
    page = Path(__file__).resolve().parents[2] / "viewer" / "analysis.html"
    if page.exists():
        (run_dir / "points" / "analisis.html").write_text(page.read_text(encoding="utf-8"), encoding="utf-8")
    return res


def format_analysis(res: dict) -> str:
    L = [f"Puntos: {len(res['points'])} · fiabilidad {res['reliability']}", f"Avisos: {res['flags']}"]
    for k, s in res["players"].items():
        L.append(f"{s['name']}: gana {s['points_won']}/{s['points']} · al saque {s['serve']['won']}/{s['serve']['n']} · "
                 f"al resto {s['receive']['won']}/{s['receive']['n']}")
        L.append(f"  golpes {s['shots']} (utilizables {s['shots_usable']}) · velocidad mediana {s['speed_median']} m/s, "
                 f"máx. {s['speed_max']} · altura sobre la red {s['clearance_median_cm']} cm")
        L.append(f"  saques {s['serve_zones']} · peloteo {s['rally_zones']} · finales {s['endings']}")
        L.append(f"  por golpes del punto {s['by_rally_length']} · {s['strokes']}")
    return "\n".join(L)
