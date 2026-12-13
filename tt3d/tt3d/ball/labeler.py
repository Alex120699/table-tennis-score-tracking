"""Herramienta mínima para etiquetar a mano la bola en un conjunto de test (aceptación del paso 3).

    tt3d label configs/PARTIDO.match.yaml --out runs/PARTIDO/balltest --n 300 [--serve 8770]

Elige ``n`` fotogramas al azar dentro de los puntos de ``points.json`` en la parte del partido reservada para
validación (no usada al entrenar), guarda la zona de juego de cada uno (y sus vecinos, para verlos en
movimiento) y sirve una página: clic sobre la bola, o tecla N si no se ve. Las etiquetas se guardan en
``labels.json`` a cada clic.
"""
from __future__ import annotations

import functools
import http.server
import json
import random
from pathlib import Path

from ..io.httpserve import RangeHandler

PAGE = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Etiquetar bola</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui;display:flex;flex-direction:column;align-items:center}
#bar{padding:8px;display:flex;gap:16px;align-items:center}
canvas{cursor:crosshair;image-rendering:pixelated;max-width:100vw}
button{background:#333;color:#ddd;border:1px solid #555;padding:4px 10px;border-radius:4px}
kbd{background:#333;padding:1px 5px;border-radius:3px}
</style></head><body>
<div id="bar"><span id="pos"></span>
<button id="prev">◀ anterior</button><button id="none">sin bola (N)</button><button id="next">siguiente ▶</button>
<span>clic = bola · <kbd>N</kbd> sin bola · <kbd>←</kbd>/<kbd>→</kbd> navegar · <kbd>espacio</kbd> ver t−1/t+1 · rueda = zoom</span></div>
<canvas id="c"></canvas>
<script>
let items=[],labels={},k=0,show=1,zoom=2;const c=document.getElementById('c'),g=c.getContext('2d');
const imgs={};function img(f){if(!imgs[f]){imgs[f]=new Image();imgs[f].src='frames/'+f+'.jpg';imgs[f].onload=draw}return imgs[f]}
async function init(){items=(await (await fetch('items.json')).json());
 try{labels=await (await fetch('labels.json?'+Date.now())).json()}catch(e){labels={}}
 k=items.findIndex(f=>!(f in labels));if(k<0)k=0;draw()}
function draw(){const f=items[k],im=img(f+show-1);if(!im.complete)return;
 c.width=im.width*zoom;c.height=im.height*zoom;g.imageSmoothingEnabled=false;g.drawImage(im,0,0,c.width,c.height);
 const l=labels[f];if(l){g.strokeStyle='#f33';g.lineWidth=2;g.beginPath();g.arc(l[0]*zoom,l[1]*zoom,8*zoom,0,7);g.stroke()}
 if(l===null){g.fillStyle='#f33';g.font='20px sans-serif';g.fillText('SIN BOLA',10,24)}
 const n=Object.keys(labels).length;
 document.getElementById('pos').textContent=`${k+1}/${items.length} · fotograma ${f}${show!=1?' ('+(show-1>0?'+':'')+(show-1)+')':''} · etiquetados ${n}`;
 [-1,1,2].forEach(d=>{if(items[k+d]!==undefined)[0,1,2].forEach(o=>img(items[k+d]+o-1))})}
async function save(){await fetch('save',{method:'POST',body:JSON.stringify(labels)})}
function go(d){k=Math.max(0,Math.min(items.length-1,k+d));show=1;draw()}
c.onclick=e=>{const r=c.getBoundingClientRect(),s=c.width/r.width;
 labels[items[k]]=[+((e.clientX-r.left)*s/zoom).toFixed(1),+((e.clientY-r.top)*s/zoom).toFixed(1)];save();go(1)};
c.onwheel=e=>{e.preventDefault();zoom=Math.max(1,Math.min(4,zoom+(e.deltaY<0?0.5:-0.5)));draw()};
document.getElementById('none').onclick=()=>{labels[items[k]]=null;save();go(1)};
document.getElementById('prev').onclick=()=>go(-1);document.getElementById('next').onclick=()=>go(1);
document.onkeydown=e=>{if(e.key=='n'||e.key=='N'){labels[items[k]]=null;save();go(1)}
 else if(e.key=='ArrowRight')go(1);else if(e.key=='ArrowLeft')go(-1);
 else if(e.key==' '){e.preventDefault();show=(show+1)%3;draw()}};
init();
</script></body></html>"""


def prepare(cfg, points_json, out_dir, n: int = 300, val_frac: float = 0.2, seed: int = 0, log=print) -> list[int]:
    from .dataset import extract_frames
    out_dir = Path(out_dir)
    pj = json.loads(Path(points_json).read_text(encoding="utf-8"))
    split = int(pj["frames"] * (1 - val_frac))
    pool = [f for p in pj["points"] if "sin_cruces" not in p["flags"]
            for f in range(p["f_start"] + 1, p["f_end"]) if f >= split]
    items_path = out_dir / "items.json"
    if items_path.exists():
        items = json.loads(items_path.read_text())
    else:
        items = sorted(random.Random(seed).sample(pool, min(n, len(pool))))
    need = {f + d for f in items for d in (-1, 0, 1)}
    log(f"  {len(items)} fotogramas de test (de {len(pool)} dentro de puntos a partir del {split})")
    extract_frames(cfg.video, cfg.zone.zone, need, out_dir / "frames", cfg.zone.scale, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    items_path.write_text(json.dumps(items))
    (out_dir / "index.html").write_text(PAGE, encoding="utf-8")
    return items


class _Handler(RangeHandler):
    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        json.loads(body)  # valida
        (Path(self.directory) / "labels.json").write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(out_dir, port: int):
    h = functools.partial(_Handler, directory=str(out_dir))
    print(f"etiquetador en http://localhost:{port}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), h).serve_forever()


def score(labels: dict, det: dict, zone, thr: float, tol: float = 5.0) -> dict:
    """Recall y precisión de la detección principal (mayor score ≥ thr) frente a las etiquetas manuales.
    ``labels``: {fotograma: [x, y] en coordenadas del recorte | None}; ``det``: salida de ``detect_video``."""
    x0, y0 = zone[:2]
    tp = fp = fn = 0
    errs = []
    for f, l in labels.items():
        d = [p for p in det.get(int(f), []) if p[2] >= thr]
        top = max(d, key=lambda p: p[2]) if d else None
        if l is None:
            fp += top is not None
            continue
        if top is None:
            fn += 1
            continue
        e = ((top[0] - x0 - l[0]) ** 2 + (top[1] - y0 - l[1]) ** 2) ** 0.5
        if e <= tol:
            tp += 1
            errs.append(e)
        else:
            fp += 1
            fn += 1
    errs.sort()
    return dict(n=len(labels), with_ball=sum(v is not None for v in labels.values()), tp=tp, fp=fp, fn=fn,
                recall=round(tp / max(1, tp + fn), 4), precision=round(tp / max(1, tp + fp), 4),
                err_px_median=round(errs[len(errs) // 2], 2) if errs else None)


def detect_items(model_path, test_dir, k: int = 3) -> dict:
    """Ejecuta un modelo sobre los fotogramas de test guardados (sin decodificar el vídeo). Coordenadas del recorte
    + origen de la zona, como ``detect_video``."""
    import torch
    import torch.nn.functional as F

    from .dataset import load_triplet
    from .net import load, peaks
    test_dir = Path(test_dir)
    x0, y0 = json.loads((test_dir / "zone.json").read_text())[:2]
    net = load(model_path)
    out = {}
    with torch.inference_mode():
        for f in json.loads((test_dir / "items.json").read_text()):
            x = torch.from_numpy(load_triplet(test_dir / "frames", f)).cuda().permute(2, 0, 1)[None].float() / 255
            H, W = x.shape[-2:]
            with torch.autocast("cuda", torch.float16):
                pk = peaks(net(F.pad(x, (0, (-W) % 16, 0, (-H) % 16))), 0.05, k)[0]
            out[f] = [[px + x0, py + y0, s] for px, py, s in pk]
    return out
