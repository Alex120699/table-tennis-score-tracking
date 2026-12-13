"""Línea de comandos.

    tt3d run VIDEO --config configs/IMG_4660.yaml --out runs/IMG_4660 [--force pose,ball_track | all]
    tt3d viewer runs/IMG_4660 --video VIDEO [--serve 8000]
    tt3d segment configs/PARTIDO.match.yaml --out runs/PARTIDO [--backend nvdec|cv2]
    tt3d ball-data configs/PARTIDO.match.yaml --out runs/PARTIDO/ballds [--detections DET.json]
    tt3d ball-train runs/PARTIDO/ballds --model runs/PARTIDO/ballnet.pt [--epochs 30] [--init MODELO]
    tt3d label configs/PARTIDO.match.yaml --out runs/PARTIDO/balltest [--n 300] [--serve 8770]
    tt3d ball-eval runs/PARTIDO/balltest --detections runs/PARTIDO/detections_MODELO.json
    tt3d calib-click configs/PARTIDO.match.yaml --out runs/PARTIDO/calib [--serve 8771]
    tt3d match3d configs/PARTIDO.match.yaml --run runs/PARTIDO [--points 0,1,5]
    tt3d annotate configs/PARTIDO.match.yaml --run runs/PARTIDO [--serve 8773]
    tt3d eval-events configs/PARTIDO.match.yaml --run runs/PARTIDO [--tol 1 2]
    tt3d lift-data configs/PARTIDO.match.yaml --out runs/PARTIDO/lift_synth.npz [--n 100000]
    tt3d lift-train runs/PARTIDO/lift_synth.npz --match-config configs/PARTIDO.match.yaml --model runs/PARTIDO/lift.pt
    tt3d lift-eval configs/PARTIDO.match.yaml --run runs/PARTIDO --model runs/PARTIDO/lift.pt
    tt3d match-players configs/PARTIDO.match.yaml --run runs/PARTIDO [--points 0,1]
    tt3d analyze runs/PARTIDO
"""
from __future__ import annotations

import argparse
import functools
import http.server
import sys
from pathlib import Path

from .config import load_config

VIEWER_SRC = Path(__file__).resolve().parent.parent / "viewer"


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # consola de Windows (cp1252) → UTF-8
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    ap =argparse.ArgumentParser(prog="tt3d", description="Reconstrucción 3D de puntos de tenis de mesa")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="ejecutar el pipeline sobre un vídeo")
    r.add_argument("video")
    r.add_argument("--config", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--force", default="", help="etapas a recalcular separadas por comas (o 'all')")

    v = sub.add_parser("viewer", help="preparar (y opcionalmente servir) el visor web de una ejecución")
    v.add_argument("run_dir")
    v.add_argument("--video", help="vídeo original, para generar punto.mp4")
    v.add_argument("--dest", help="carpeta del visor (por defecto RUN_DIR/viewer)")
    v.add_argument("--serve", type=int, metavar="PUERTO")

    b = sub.add_parser("bench", help="medir las etapas sobre una ventana de un vídeo largo y extrapolar")
    b.add_argument("video")
    b.add_argument("--start", type=int, default=0)
    b.add_argument("--frames", type=int, default=600)
    b.add_argument("--out", required=True)

    g = sub.add_parser("segment", help="partir un partido completo en puntos (points.json)")
    g.add_argument("match_config")
    g.add_argument("--out", required=True)
    g.add_argument("--backend", default="auto", choices=["auto", "nvdec", "cv2"])

    d = sub.add_parser("ball-data", help="autoetiquetar la bola en un partido y guardar el conjunto de entrenamiento")
    d.add_argument("match_config")
    d.add_argument("--out", required=True)
    d.add_argument("--detections", help="detecciones de un modelo anterior (autoentrenamiento); por defecto, "
                                        "la heurística (activity.json)")
    d.add_argument("--thr", type=float, default=0.3)
    d.add_argument("--pos-span", type=float, default=120,
                   help="recorrido mínimo (px) de las trayectorias de --detections que se toman como positivos")

    t = sub.add_parser("ball-train", help="entrenar el detector de bola en la GPU")
    t.add_argument("data")
    t.add_argument("--model", required=True)
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--init")

    lb = sub.add_parser("label", help="preparar y servir el etiquetado manual del conjunto de test de la bola")
    lb.add_argument("match_config")
    lb.add_argument("--out", required=True)
    lb.add_argument("--points", help="points.json (por defecto, el de la carpeta del partido)")
    lb.add_argument("--n", type=int, default=300)
    lb.add_argument("--serve", type=int, metavar="PUERTO")

    e = sub.add_parser("ball-eval", help="recall y precisión frente a las etiquetas manuales")
    e.add_argument("test_dir")
    e.add_argument("--detections", help="detecciones del partido (detections_MODELO.json)")
    e.add_argument("--model", help="o un modelo, que se ejecuta solo sobre los fotogramas de test")
    e.add_argument("--thr", type=float, nargs="+", default=[0.3])
    e.add_argument("--tol", type=float, nargs="+", default=[5.0, 10.0])

    k = sub.add_parser("calib-click", help="calibrar la cámara de un partido con clics en el navegador")
    k.add_argument("match_config")
    k.add_argument("--out", required=True)
    k.add_argument("--serve", type=int, metavar="PUERTO")

    m3 = sub.add_parser("match3d", help="reconstruir en 3D todos los puntos de un partido segmentado")
    m3.add_argument("match_config")
    m3.add_argument("--run", required=True, help="carpeta con points.json y las detecciones del modelo")
    m3.add_argument("--points", help="ids separados por comas (por defecto, todos)")

    an = sub.add_parser("annotate", help="marcar a mano golpes, botes y red de algunos puntos (referencia)")
    an.add_argument("match_config")
    an.add_argument("--run", required=True)
    an.add_argument("--serve", type=int, metavar="PUERTO")

    ev = sub.add_parser("eval-events", help="eventos automáticos frente a las marcas manuales")
    ev.add_argument("match_config")
    ev.add_argument("--run", required=True)
    ev.add_argument("--tol", type=int, nargs="+", default=[1, 2], help="tolerancia en fotogramas")

    ld = sub.add_parser("lift-data", help="peloteos sintéticos con la cámara del partido (red primero 3D)")
    ld.add_argument("match_config")
    ld.add_argument("--out", required=True)
    ld.add_argument("--n", type=int, default=100000)
    lt = sub.add_parser("lift-train", help="entrenar la red primero 3D con peloteos sintéticos")
    lt.add_argument("data")
    lt.add_argument("--match-config", required=True, help="para la zona del detector")
    lt.add_argument("--model", required=True)
    lt.add_argument("--epochs", type=int, default=30)
    le = sub.add_parser("lift-eval", help="eventos de la red primero 3D frente a las marcas manuales")
    le.add_argument("match_config")
    le.add_argument("--run", required=True)
    le.add_argument("--model", required=True)
    le.add_argument("--thr", type=float, default=0.3)

    mp_ = sub.add_parser("match-players", help="añadir los jugadores en 3D a las escenas de match3d")
    mp_.add_argument("match_config")
    mp_.add_argument("--run", required=True)
    mp_.add_argument("--points", help="ids separados por comas (por defecto, todos)")
    mp_.add_argument("--workers", type=int, default=2, help="procesos con la GPU")
    mp_.add_argument("--redetect", action="store_true", help="repetir personas y pose aunque ya estén")
    mp_.add_argument("--mediapipe", action="store_true", help="método anterior (MediaPipe en CPU, sin identidad)")

    az = sub.add_parser("analyze", help="estadísticas del partido y fiabilidad de cada punto (analysis.json)")
    az.add_argument("run_dir")

    pl = sub.add_parser("pipeline", help="un partido de punta a punta, reanudable (bola, 3D, jugadores, análisis)")
    pl.add_argument("match_config", nargs="?", help="configuración del partido (o --request)")
    pl.add_argument("--run", required=True)
    pl.add_argument("--request", help="petición mínima en JSON: vídeo y los 6 clics de la mesa")
    pl.add_argument("--redo", default="", help="pasos a repetir, separados por comas: ball, match3d, players")

    cc = sub.add_parser("calib-check", help="comprobar 6 clics de la mesa (JSON por la entrada estándar → JSON)")
    cc.add_argument("--size", nargs=2, type=int, default=[3840, 2160], metavar=("ANCHO", "ALTO"))

    a = ap.parse_args(argv)
    if a.cmd == "calib-check":
        import json

        from .calib.table import check_table_clicks
        try:
            out = check_table_clicks(json.loads(sys.stdin.read()), *a.size)
        except ValueError as e:
            out = dict(error=str(e))
        print(json.dumps(out, ensure_ascii=False))
        return
    if a.cmd == "pipeline":
        from .match_pipeline import run_pipeline

        sys.exit(run_pipeline(a.run, a.match_config, a.request, [x for x in a.redo.split(",") if x]))
    if a.cmd == "analyze":
        from .report.analysis import analyze_match, format_analysis

        print(format_analysis(analyze_match(a.run_dir)))
        return
    if a.cmd == "match-players":
        from .segment.points import load_match_config

        pts = [int(x) for x in a.points.split(",")] if a.points else None
        if a.mediapipe:
            from .pose.match_pose import run_match_players
            run_match_players(load_match_config(a.match_config), a.run, pts)
        else:
            from .pose.players3d import run_match_players
            run_match_players(load_match_config(a.match_config), a.run, pts, workers=a.workers, redetect=a.redetect)
        return
    if a.cmd in ("lift-data", "lift-train", "lift-eval"):
        if a.cmd == "lift-data":
            from .lift.train import make

            make(a.match_config, a.out, a.n)
        elif a.cmd == "lift-train":
            from .lift.train import train
            from .segment.points import load_match_config

            train(a.data, load_match_config(a.match_config).zone.zone, a.model, a.epochs)
        else:
            from .lift.infer import evaluate_points
            from .lift.net import load

            evaluate_points(load(a.model), a.match_config, a.run, a.thr)
        return
    if a.cmd == "eval-events":
        from .events.evaluate import evaluate

        evaluate(a.match_config, a.run, a.tol)
        return
    if a.cmd == "annotate":
        from .events.annotate import prepare, serve
        from .segment.points import load_match_config

        out = prepare(load_match_config(a.match_config), a.run)
        if a.serve:
            serve(out, a.serve)
        return
    if a.cmd == "match3d":
        from .match3d import run_match3d
        from .segment.points import load_match_config

        cfg = load_match_config(a.match_config)
        pts = {int(x) for x in a.points.split(",")} if a.points else None
        run_match3d(cfg, a.run, pts, cfg.preview_video, VIEWER_SRC)
        return
    if a.cmd == "calib-click":
        from .calib.clicker import prepare, serve
        from .io.stream import stream_info
        from .segment.points import load_match_config

        video = load_match_config(a.match_config).video
        prepare(video, a.out)
        print(f"fotogramas en {a.out}")
        if a.serve:
            i = stream_info(video)
            serve(a.out, a.serve, (i.width, i.height))
        return
    if a.cmd.startswith("ball-") or a.cmd == "label":
        return _ball_cmd(a)
    if a.cmd == "segment":
        from .segment.points import load_match_config, run_segmentation

        run_segmentation(load_match_config(a.match_config), a.out, a.backend)
        return
    if a.cmd == "bench":
        from .bench import run_bench

        run_bench(a.video, a.start, a.frames, a.out)
        return
    if a.cmd == "run":
        from .pipeline import STAGES, Pipeline

        force = {s.strip() for s in a.force.split(",") if s.strip()}
        unknown = force - set(STAGES) - {"all"}
        if unknown:
            ap.error(f"etapas desconocidas: {sorted(unknown)}; válidas: {STAGES} o all")
        Pipeline(a.video, load_config(a.config), a.out, force).run()
    elif a.cmd == "viewer":
        from .pipeline import prepare_viewer

        dest = Path(a.dest or Path(a.run_dir) / "viewer")
        prepare_viewer(a.run_dir, a.video, VIEWER_SRC, dest, preview=bool(a.video))
        print(f"visor en {dest}")
        if a.serve:
            from .io.httpserve import RangeHandler

            handler = functools.partial(RangeHandler, directory=str(dest))
            print(f"sirviendo en http://localhost:{a.serve}/")
            http.server.ThreadingHTTPServer(("127.0.0.1", a.serve), handler).serve_forever()


def _ball_cmd(a):
    import json

    if a.cmd == "ball-eval":
        from .ball.labeler import detect_items, score

        if a.model:
            det = detect_items(a.model, a.test_dir)
        else:
            det = {int(f): v for f, v in json.loads(Path(a.detections).read_text())["detections"].items()}
        lab = json.loads((Path(a.test_dir) / "labels.json").read_text())
        zone = json.loads((Path(a.test_dir) / "zone.json").read_text())
        for tol in a.tol:
            for thr in a.thr:
                print(f"tolerancia {tol:g} px, umbral {thr:g}:", json.dumps(score(lab, det, zone, thr, tol)))
        return
    if a.cmd == "ball-train":
        from .ball.net import load
        from .ball.train import evaluate, train

        r = train(a.data, a.model, epochs=a.epochs, init=a.init)
        print(json.dumps(dict(train_s=r["train_s"], **evaluate(load(a.model), a.data))))
        return
    from .segment.points import load_match_config

    cfg = load_match_config(a.match_config)
    if a.cmd == "label":
        from .ball.labeler import prepare, serve

        pts = a.points or Path(a.out).parent / "points.json"
        prepare(cfg, pts, a.out, a.n)
        (Path(a.out) / "zone.json").write_text(json.dumps(list(cfg.zone.zone)))
        if a.serve:
            serve(a.out, a.serve)
        return
    if a.cmd == "ball-data":
        from .ball import dataset
        from .ball.track import build_tracks
        from .io.stream import stream_info

        quiet = lambda *x: None
        d = json.loads((Path(a.out).parent / "activity.json").read_text())
        tracks = build_tracks({int(f): p for f, p in zip(d["frames"], d["candidates"])}, {}, 1920, 1080,
                              cfg.track, log=quiet)
        pos_tracks, extra = [], None
        if a.detections:  # autoentrenamiento: trayectorias del modelo anterior + sus detecciones quietas
            det = json.loads(Path(a.detections).read_text())["detections"]
            C = {int(f): [p[:2] for p in v if p[2] >= a.thr] for f, v in det.items()}
            pos_tracks = build_tracks(C, {}, 1920, 1080, cfg.track, log=quiet)
            extra = dataset.static_detections(C)
        dataset.build(cfg.video, cfg.zone.zone, tracks, a.out, stream_info(cfg.video).frames,
                      scale=cfg.zone.scale, pos_tracks=pos_tracks, extra_neg=extra, pos_min_span=a.pos_span)


if __name__ == "__main__":
    main()
