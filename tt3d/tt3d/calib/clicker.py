"""Calibración de un vídeo nuevo con clics en el navegador (las 4 esquinas de la mesa y lo alto de la red).

    tt3d calib-click configs/PARTIDO.match.yaml --out runs/PARTIDO/calib [--serve 8771]

Se guardan unos cuantos fotogramas repartidos por el vídeo a resolución completa (la cámara está fija: se puede
cambiar de fotograma si un jugador tapa una esquina). Las esquinas se marcan en orden alrededor de la mesa, en
cualquier sentido y empezando por cualquiera; luego los dos extremos superiores de la red.
La correspondencia con el mundo (qué esquina es cuál) se resuelve probando los giros posibles y quedándose con
el de menor error de reproyección, con el convenio de que la cámara está en el lado Z > 0.
"""
from __future__ import annotations

import functools
import http.server
import json
from pathlib import Path

from ..io.httpserve import RangeHandler

import numpy as np

from ..config import NET_POST_X, NET_TOP_Y, TABLE_HALF_L, TABLE_HALF_W, TABLE_Y, CalibCfg

W, L, Y = TABLE_HALF_W, TABLE_HALF_L, TABLE_Y
# esquinas en sentido horario visto desde arriba (eje Y hacia arriba): X a la derecha, Z hacia la cámara
CORNERS_CW = [(-W, Y, -L), (W, Y, -L), (W, Y, L), (-W, Y, L)]
NET_TOPS = [(-NET_POST_X, NET_TOP_Y, 0.0), (NET_POST_X, NET_TOP_Y, 0.0)]

PAGE = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Calibrar cámara</title>
<style>
body{margin:0;background:#111;color:#ddd;font:14px system-ui}
#bar{padding:8px 12px;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
#wrap{position:relative}#c{width:100%;cursor:crosshair;display:block}
#loupe{position:fixed;pointer-events:none;border:2px solid #fc0;width:220px;height:220px;display:none}
button{background:#333;color:#ddd;border:1px solid #555;padding:4px 10px;border-radius:4px}
b{color:#fc0}kbd{background:#333;padding:1px 5px;border-radius:3px}
</style></head><body>
<div id="bar"><span id="msg"></span><button id="undo">deshacer (Z)</button><button id="skip">no se ve (S)</button>
<span>fotograma: <span id="frames"></span></span><span id="res"></span></div>
<div id="wrap"><canvas id="c"></canvas></div><canvas id="loupe" width="220" height="220"></canvas>
<script>
const STEPS=['esquina 1 de la mesa (cualquiera)','esquina 2 (la siguiente rodeando la mesa)',
 'esquina 3 (la siguiente, mismo sentido)','esquina 4 (la que falta)',
 'extremo superior IZQUIERDO de la red (poste izquierdo según se ve en la imagen)','extremo superior DERECHO de la red'];
let frames=[],cur=0,pts=[],img=new Image();const c=document.getElementById('c'),g=c.getContext('2d'),
 lp=document.getElementById('loupe'),lg=lp.getContext('2d');
async function init(){frames=await (await fetch('frames.json')).json();
 try{pts=(await (await fetch('clicks.json?'+Date.now())).json()).points}catch(e){pts=[]}
 document.getElementById('frames').innerHTML=frames.map((f,i)=>`<button onclick="show(${i})">${i+1}</button>`).join(' ');show(0)}
function show(i){cur=i;img=new Image();img.onload=draw;img.src='f'+frames[i]+'.jpg'}
function draw(){c.width=img.width;c.height=img.height;g.drawImage(img,0,0);
 pts.forEach((p,i)=>{if(!p)return;g.strokeStyle=i<4?'#0f0':'#f0f';g.lineWidth=4;g.beginPath();g.arc(p[0],p[1],18,0,7);g.stroke();
  g.fillStyle='#fc0';g.font='bold 44px sans-serif';g.fillText(i<4?String(i+1):(i==4?'R1':'R2'),p[0]+22,p[1]-22)});
 const k=pts.length;document.getElementById('msg').innerHTML=k<6?`Clic en: <b>${STEPS[k]}</b> (${k+1}/6) · rueda: lupa`:'<b>Hecho.</b> Puedes cerrar la página.'}
async function save(){await fetch('save',{method:'POST',body:JSON.stringify({points:pts,frame:frames[cur]})});
 if(pts.length==6){const r=await (await fetch('result.json?'+Date.now())).json().catch(()=>null);
  document.getElementById('res').textContent=r?`error medio ${r.mean_error_px.toFixed(1)} px`:''}}
function pos(e){const r=c.getBoundingClientRect(),s=c.width/r.width;return[(e.clientX-r.left)*s,(e.clientY-r.top)*s]}
let mag=4;c.onwheel=e=>{e.preventDefault();mag=Math.max(2,Math.min(10,mag+(e.deltaY<0?1:-1)));c.onmousemove(e)};
c.onmousemove=e=>{const[x,y]=pos(e);lp.style.display='block';lp.style.left=(e.clientX+20)+'px';lp.style.top=(e.clientY+20)+'px';
 lg.imageSmoothingEnabled=false;const s=220/mag;lg.drawImage(c,x-s/2,y-s/2,s,s,0,0,220,220);
 lg.strokeStyle='#f00';lg.beginPath();lg.moveTo(110,95);lg.lineTo(110,125);lg.moveTo(95,110);lg.lineTo(125,110);lg.stroke()};
c.onmouseleave=()=>lp.style.display='none';
c.onclick=e=>{if(pts.length>=6)return;const[x,y]=pos(e);pts.push([+x.toFixed(1),+y.toFixed(1)]);draw();save()};
document.getElementById('undo').onclick=()=>{pts.pop();draw();save()};
document.getElementById('skip').onclick=()=>{if(pts.length<6){pts.push(null);draw();save()}};
document.onkeydown=e=>{if(e.key=='z'||e.key=='Z')document.getElementById('undo').click();
 if(e.key=='s'||e.key=='S')document.getElementById('skip').click()};
init();
</script></body></html>"""


def prepare(video, out_dir, n: int = 6) -> list[int]:
    import cv2

    from ..io.stream import FrameStream, stream_info
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    N = stream_info(video).frames
    frames = [int(N * (k + 0.5) / n) for k in range(n)]
    for f in frames:
        p = out_dir / f"f{f}.jpg"
        if not p.exists():
            im = next(iter(FrameStream(video, f, f + 1)))[1]
            cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 92])
    (out_dir / "frames.json").write_text(json.dumps(frames))
    (out_dir / "index.html").write_text(PAGE, encoding="utf-8")
    return frames


def solve(points: list, width: int, height: int):
    """Clics → (cámara, info, CalibCfg). ``points``: 4 esquinas rodeando la mesa (o None si no se ve) y los
    extremos superiores izquierdo y derecho de la red según la imagen."""
    from .table import calibrate
    corners, nets = points[:4], points[4:6]
    best = None
    orders = [[CORNERS_CW[(i + rot) % 4] for i in range(4)] for rot in range(4)]
    orders += [w[::-1] for w in orders]  # también en sentido antihorario
    for world in orders:
        for net_world in (NET_TOPS, NET_TOPS[::-1]):
            img, obj = [], []
            for p, w in list(zip(corners, world)) + list(zip(nets, net_world)):
                if p is not None:
                    img.append(list(p))
                    obj.append(list(w))
            if len(img) < 4:
                raise ValueError("hacen falta al menos 4 puntos visibles")
            cfg = CalibCfg(image_points=img, world_points=obj)
            try:
                cam, info = calibrate(cfg, width, height)
            except RuntimeError:
                continue
            if cam.center[2] < 0:  # convenio: cámara en el lado Z > 0 (giro de 180° equivalente)
                continue
            if best is None or info["mean_error_px"] < best[1]["mean_error_px"]:
                best = (cam, info, cfg)
    if best is None:
        raise RuntimeError("ninguna asignación de esquinas da una cámara válida")
    return best


class _Handler(RangeHandler):
    size = (3840, 2160)

    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        root = Path(self.directory)
        (root / "clicks.json").write_text(json.dumps(d))
        if len(d["points"]) == 6:
            try:
                cam, info, cfg = solve(d["points"], *self.size)
                (root / "result.json").write_text(json.dumps(dict(
                    info, image_points=cfg.image_points, world_points=cfg.world_points,
                    camera=dict(K=cam.K.tolist(), rvec=cam.rvec.tolist(), tvec=cam.tvec.tolist()))))
            except Exception as e:  # noqa: BLE001  se informa en la página
                (root / "result.json").write_text(json.dumps(dict(error=str(e), mean_error_px=float("nan"))))
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(out_dir, port: int, size=(3840, 2160)):
    h = functools.partial(type("H", (_Handler,), dict(size=tuple(size))), directory=str(out_dir))
    print(f"calibración en http://localhost:{port}/")
    http.server.ThreadingHTTPServer(("127.0.0.1", port), h).serve_forever()
