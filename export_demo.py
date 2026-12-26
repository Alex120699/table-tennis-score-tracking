"""Exporta partidos ya analizados a una demo estática de solo lectura (para GitHub Pages o Cloudflare Pages).

    .venv\\Scripts\\python.exe export_demo.py 17 [otros ids] --out demo

La demo es la misma interfaz (static/index.html y app.js) leyendo archivos en vez del servidor:
- las respuestas JSON de la API se guardan en ``api/…json``;
- los fotogramas, el marcador recortado y lo que leyó el OCR se guardan para el instante de cada punto
  (la demo enseña el más cercano al que se pida);
- el 3D (``analisis.html`` y el visor de cada punto) se copia tal cual.
Un pequeño script (``demo.js``) redirige las peticiones a esos archivos y bloquea todo lo que escribe:
analizar, corregir puntos, borrar, marcar la mesa… La pestaña Jugadores se oculta porque los perfiles
mezclan partidos que no están en la demo.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import app as server  # noqa: E402  (el servidor Flask: se usa su cliente de pruebas, sin arrancarlo)
import analysis3d  # noqa: E402

FRAME_WIDTH = 1600  # los fotogramas 4K pesan demasiado para una web


def get(client, url: str):
    res = client.get(url)
    if res.status_code != 200:
        raise RuntimeError(f"{url}: HTTP {res.status_code}")
    return res


def save_json(out: Path, rel: str, data) -> None:
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")


def save_bytes(out: Path, rel: str, data: bytes) -> None:
    path = out / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def shrink_jpeg(data: bytes, width: int) -> tuple[bytes, float]:
    """La imagen reducida a ``width`` de ancho y la escala aplicada (1 si ya era más pequeña)."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[1] <= width:
        return data, 1.0
    scale = width / img.shape[1]
    img = cv2.resize(img, (width, round(img.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes(), scale


def export_match(client, out: Path, mid: int) -> dict:
    m = get(client, f"/api/matches/{mid}").get_json()
    m["video_path"] = ""  # ruta local del PC: no pinta nada en una web
    save_json(out, f"api/matches/{mid}.json", m)
    try:
        save_bytes(out, f"api/matches/{mid}/thumb.jpg", get(client, f"/api/matches/{mid}/thumb").data)
    except RuntimeError:
        pass
    save_bytes(out, f"api/matches/{mid}/csv.csv", get(client, f"/api/matches/{mid}/csv").data)
    save_bytes(out, f"api/matches/{mid}/log.txt", get(client, f"/api/matches/{mid}/log").data)

    # instantes que la ficha puede enseñar: el de cada punto de la tabla
    # (la ficha pide segundos enteros: los de cada fila, redondeados)
    times = sorted({int(round(float(p["t"]))) for p in m.get("players", []) if p.get("t") is not None})
    frames, boards, scale = [], [], 1.0
    for i, t in enumerate(times):
        key = str(t)
        try:
            small, scale = shrink_jpeg(get(client, f"/api/matches/{mid}/frame?t={t}").data, FRAME_WIDTH)
            save_bytes(out, f"api/matches/{mid}/frame/{key}.jpg", small)
            frames.append(t)
        except RuntimeError as exc:
            print("  sin fotograma:", exc)
        try:
            r = get(client, f"/api/matches/{mid}/inspect?t={t}").get_json()
            # el marcador recortado que la ficha pide justo después (el de la lectura más cercana a t)
            if r.get("samples"):
                s = min(r["samples"], key=lambda s: abs(s["t"] - t))
                roi = s["roi"]
                q = f"t={s['t']}&x={roi['x']}&y={roi['y']}&w={roi['w']}&h={roi['h']}&shear={r['shear']}"
                save_bytes(out, f"api/matches/{mid}/board/{int(s['t'])}.jpg",
                           get(client, f"/api/matches/{mid}/board?{q}").data)
                boards.append(int(s["t"]))
            # el recuadro se dibuja sobre el fotograma reducido: sus coordenadas, a la misma escala
            for smp in r.get("samples", []):
                smp["roi"] = {k: round(v * scale) for k, v in smp["roi"].items()}
            save_json(out, f"api/matches/{mid}/inspect/{key}.json", r)
        except RuntimeError as exc:
            print("  sin lectura:", exc)
        print(f"  partido {mid}: instantes {i + 1}/{len(times)}", end="\r")
    print()

    st3 = get(client, f"/api/matches/{mid}/3d").get_json()
    if st3.get("state") == "running":
        print(f"  AVISO: el 3D del partido {mid} sigue en marcha; la demo lo enseñará a medias")
        st3["demo_note"] = (f"El análisis 3D de este partido aún se estaba calculando ({st3.get('message') or ''}) "
                            "cuando se generó la demo: los puntos 3D pueden estar incompletos.")
        st3["state"] = "partial"  # así la interfaz no se queda esperando a que avance
    st3["configured"] = st3.get("configured", False)
    save_json(out, f"api/matches/{mid}/3d.json", st3)
    save_json(out, f"api/matches/{mid}/3d/points.json", get(client, f"/api/matches/{mid}/3d/points").get_json())
    save_bytes(out, f"api/matches/{mid}/3d/log.txt", get(client, f"/api/matches/{mid}/3d/log").data)
    src = analysis3d.run_dir(mid) / "points"
    if src.is_dir():
        shutil.copytree(src, out / "m" / str(mid) / "3d", dirs_exist_ok=True)
    return {"frames": frames, "inspect": frames, "boards": sorted(set(boards))}


HOW_PAGE = """<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Cómo funciona · Spinline</title><link rel="icon" href="static/app.ico">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
body { margin: 0; background: radial-gradient(900px 380px at 50% -160px, rgba(244,255,90,.10), transparent 70%), #0a0a09;
  color: #f5f5f0; font: 15px/1.6 "JetBrains Mono", monospace; }
main { max-width: 1100px; margin: 0 auto; padding: 32px 20px 64px; }
a { color: #f4ff5a; }
h1 { font: 800 34px/1.1 "Inter Tight", sans-serif; letter-spacing: -0.03em; margin: 18px 0 8px; }
p { color: #a9a9a0; max-width: 760px; }
video { width: 100%; border: 1px solid #262623; border-radius: 8px; background: #000; margin-top: 16px; }
</style></head>
<body><main>
<a href="./">← Volver a la demo</a>
<h1>Cómo funciona Spinline</h1>
<p>Del vídeo de un móvil a la bola en 3D: detectar la bola, calibrar la cámara, simular peloteos,
entrenar la red 3D para esa cámara y reconstruir cada punto del partido.</p>
<video src="como_funciona_spinline.mp4" controls autoplay muted loop playsinline></video>
</main></body></html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ids", nargs="+", type=int)
    ap.add_argument("--out", default="demo")
    args = ap.parse_args()
    out = (ROOT / args.out).resolve()
    if out.exists():
        for child in out.iterdir():  # se conserva .git si la carpeta ya es el repositorio publicado
            if child.name != ".git":
                shutil.rmtree(child) if child.is_dir() else child.unlink()
    out.mkdir(parents=True, exist_ok=True)

    client = server.app.test_client()
    matches = [m for m in get(client, "/api/matches").get_json() if m["id"] in args.ids]
    save_json(out, "api/matches.json", matches)
    save_json(out, "api/job.json", {"stage": "idle", "message": ""})
    index = {}
    for mid in args.ids:
        print(f"Partido {mid}…")
        index[mid] = export_match(client, out, mid)
    save_json(out, "api/demo-index.json", index)

    static = ROOT / "static"
    html = (static / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/app.ico"', 'href="static/app.ico"')
    html = html.replace('<script src="/static/app.js"></script>',
                        '<script src="static/demo.js"></script>\n<script src="static/app.js"></script>')
    if "static/demo.js" not in html:
        raise SystemExit("No encuentro la etiqueta <script> de app.js en index.html")
    (out / "index.html").write_text(html, encoding="utf-8")
    (out / "static").mkdir(exist_ok=True)
    for name in ("app.js", "app.ico"):
        shutil.copy2(static / name, out / "static" / name)
    shim = (ROOT / "demo_shim.js").read_text(encoding="utf-8")
    (out / "static" / "demo.js").write_text(
        f"window.DEMO_INDEX = {json.dumps(index, separators=(',', ':'))};\n{shim}", encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    video = ROOT / "docs" / "como_funciona_spinline.mp4"
    if video.is_file():
        shutil.copy2(video, out / "como_funciona_spinline.mp4")
        (out / "como-funciona.html").write_text(HOW_PAGE, encoding="utf-8")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file() and ".git" not in p.parts)
    print(f"Demo en {out} ({size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
