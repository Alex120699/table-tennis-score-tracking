"""Herramienta para marcar a mano los golpes, botes y toques de red de unos cuantos puntos (referencia del
paso 4).

    tt3d annotate configs/PARTIDO.match.yaml --run runs/PARTIDO [--serve 8773]

Recorta un vídeo ligero por punto (con sonido: los botes se oyen) y sirve una página para recorrer el punto
fotograma a fotograma y marcar con G (golpe), B (bote) o R (red). Las marcas se guardan en
``annotate/events_manual.json`` con fotogramas absolutos del vídeo.
"""
from __future__ import annotations

import functools
import http.server
import json
from pathlib import Path

from ..io.httpserve import RangeHandler

PAGE = r"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Marcar eventos</title>
<style>
:root{--bg:#111;--fg:#ddd;--mut:#999}
body{margin:0;background:var(--bg);color:var(--fg);font:14px system-ui;display:flex;flex-direction:column;align-items:center}
#bar,#bar2{padding:6px 10px;display:flex;gap:10px;align-items:center;flex-wrap:wrap;justify-content:center}
#wrap{position:relative;max-width:100vw}video{display:block;max-width:100vw;width:1280px}
#ov{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
button,select{background:#333;color:var(--fg);border:1px solid #555;padding:4px 10px;border-radius:4px}
kbd{background:#333;padding:1px 5px;border-radius:3px}.m{display:inline-block;margin:2px;padding:2px 6px;border-radius:4px;cursor:pointer}
.G{background:#2a6fdb}.B{background:#c9832b}.R{background:#9b4bd6}#info{font-family:monospace}
</style></head><body>
<div id="bar"><select id="pt"></select><span id="info"></span>
<button id="done">punto revisado ✓</button><label><input type="checkbox" id="snd"> sonido</label></div>
<div id="wrap"><video id="v" preload="auto"></video><canvas id="ov"></canvas></div>
<div id="bar2"><span><kbd>←</kbd>/<kbd>→</kbd> 1 fotograma · <kbd>Mayús</kbd>+flecha 10 · <kbd>espacio</kbd> play/pausa ·
<kbd>G</kbd> golpe · <kbd>B</kbd> bote · <kbd>R</kbd> red · <kbd>Supr</kbd> borra la marca de este fotograma ·
clic en una marca = ir a ella</span></div>
<div id="marks"></div>
<script>
let P=[],ann={},cur=null,FPS=60;const v=document.getElementById('v'),ov=document.getElementById('ov'),g=ov.getContext('2d');
const K={g:'G',b:'B',r:'R'},NAME={G:'golpe',B:'bote',R:'red'};
async function init(){const d=await (await fetch('points.json')).json();P=d.points;FPS=d.fps;
 try{ann=await (await fetch('events_manual.json?'+Date.now())).json()}catch(e){ann={}}
 const s=document.getElementById('pt');s.innerHTML=P.map(p=>`<option value="${p.id}">punto ${p.id} (${p.t0.toFixed(1)} s)${ann[p.id]&&ann[p.id].done?' ✓':''}</option>`).join('');
 s.onchange=()=>load(+s.value);load(P[0].id)}
function load(id){cur=P.find(p=>p.id==id);document.getElementById('pt').value=id;v.src='clips/'+id+'.mp4';v.onloadeddata=()=>{seekF(cur.f0);draw()}}
const fNow=()=>cur.f0+Math.floor(v.currentTime*FPS+1e-3);
function seekF(f){v.pause();v.currentTime=Math.max(0,(f-cur.f0+0.5)/FPS)}
function A(){return ann[cur.id]||(ann[cur.id]={events:[],done:false})}
async function save(){await fetch('save',{method:'POST',body:JSON.stringify(ann)})}
function mark(k){const f=fNow(),a=A();a.events=a.events.filter(e=>e.f!=f);if(k)a.events.push({f,kind:k});a.events.sort((x,y)=>x.f-y.f);save();draw()}
function draw(){if(!cur)return;const f=fNow(),a=A();
 document.getElementById('info').textContent=`fotograma ${f} · t ${(f/FPS).toFixed(2)} s`+(a.done?' · revisado':'');
 document.getElementById('marks').innerHTML=a.events.map(e=>`<span class="m ${e.kind}" onclick="seekF(${e.f})">${NAME[e.kind]} ${e.f}</span>`).join('');
 ov.width=v.clientWidth;ov.height=v.clientHeight;g.clearRect(0,0,ov.width,ov.height);
 const b=cur.ball[f];if(b){const s=ov.width/1920;g.strokeStyle='#0f0';g.lineWidth=1.5;g.beginPath();g.arc(b[0]*s,b[1]*s,9,0,7);g.stroke()}
 const e=a.events.find(e=>e.f==f);if(e){g.fillStyle='#fff';g.font='bold 22px sans-serif';g.fillText(NAME[e.kind].toUpperCase(),12,30)}}
v.addEventListener('timeupdate',draw);v.addEventListener('seeked',draw);
document.getElementById('snd').onchange=e=>v.muted=!e.target.checked;v.muted=true;
document.getElementById('done').onclick=()=>{A().done=!A().done;save();draw();
 const o=document.querySelector(`#pt option[value="${cur.id}"]`);o.textContent=o.textContent.replace(' ✓','')+(A().done?' ✓':'')};
document.onkeydown=e=>{if(e.target.tagName=='SELECT')return;const k=e.key.toLowerCase();
 if(k=='arrowright'||k=='arrowleft'){e.preventDefault();seekF(fNow()+(k=='arrowright'?1:-1)*(e.shiftKey?10:1))}
 else if(k==' '){e.preventDefault();v.paused?v.play():v.pause()}
 else if(K[k])mark(K[k]);else if(k=='delete'||k=='backspace')mark(null)};
setInterval(()=>{if(!v.paused)draw()},50);
init();
</script></body></html>"""


def prepare(cfg, run_dir, out_dir=None, pad: int = 30, log=print) -> Path:
    from ..ball.link import link
    from ..io.stream import stream_info
    from ..match3d import clip
    run_dir = Path(run_dir)
    out = Path(out_dir or run_dir / "annotate")
    (out / "clips").mkdir(parents=True, exist_ok=True)
    fps = stream_info(cfg.video).fps
    pts = json.loads((run_dir / "points.json").read_text(encoding="utf-8"))["points"]
    det_path = run_dir / f"detections_{Path(cfg.ball_model).stem}.json" if cfg.ball_model else None
    det = ({int(k): v for k, v in json.loads(det_path.read_text())["detections"].items()}
           if det_path and det_path.exists() else {})
    rows = []
    for p in pts:
        f0, f1 = max(0, p["f_start"] - pad), p["f_end"] + pad
        dst = out / "clips" / f"{p['id']}.mp4"
        if not dst.exists():
            clip(cfg.preview_video or cfg.video, dst, f0, f1 - f0 + 1, fps)
        ch = link(det, f0, f1) if det else []
        ball = {f: [round(v[0], 1), round(v[1], 1)] for f, v in ch[0].frames.items()} if ch else {}
        rows.append(dict(id=p["id"], f0=f0, f1=f1, t0=f0 / fps, ball=ball))
    (out / "points.json").write_text(json.dumps(dict(fps=fps, points=rows)))
    (out / "index.html").write_text(PAGE, encoding="utf-8")
    log(f"  {len(rows)} puntos en {out}")
    return out


class _Handler(RangeHandler):
    def do_POST(self):
        if self.path != "/save":
            self.send_error(404)
            return
        body = self.rfile.read(int(self.headers["Content-Length"]))
        json.loads(body)
        (Path(self.directory) / "events_manual.json").write_bytes(body)
        self.send_response(204)
        self.end_headers()

    def log_message(self, *a):
        pass


def serve(out_dir, port: int):
    print(f"marcar eventos en http://localhost:{port}/")
    h = functools.partial(_Handler, directory=str(out_dir))
    http.server.ThreadingHTTPServer(("127.0.0.1", port), h).serve_forever()


def score_events(manual: list[dict], auto: list[dict], tol: int = 2) -> dict:
    """Emparejamiento uno a uno por tipo y ±``tol`` fotogramas. ``kind``: G/B/R o hit/bounce/net."""
    norm = {"G": "hit", "B": "bounce", "R": "net"}
    M = [(e["f"], norm.get(e["kind"], e["kind"])) for e in manual]
    A = [(e["f"], norm.get(e["kind"], e["kind"])) for e in auto]
    used, tp = set(), 0
    for f, k in M:
        c = [(abs(g - f), j) for j, (g, kk) in enumerate(A) if kk == k and j not in used and abs(g - f) <= tol]
        if c:
            used.add(min(c)[1])
            tp += 1
    fp, fn = len(A) - tp, len(M) - tp
    p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
    return dict(tp=tp, fp=fp, fn=fn, precision=round(p, 3), recall=round(r, 3),
                f1=round(2 * p * r / max(1e-9, p + r), 3))
