"""Red que dice, en cada instante del vídeo, si se está jugando un punto.

    tt3d\\.venv\\Scripts\\python.exe rally.py features      # una vez por partido
    tt3d\\.venv\\Scripts\\python.exe rally.py eval          # deja un partido fuera cada vez y lo mide
    tt3d\\.venv\\Scripts\\python.exe rally.py train         # entrena con todo y escribe los cortes propuestos

Una ResNet50 preentrenada (congelada) resume cada fotograma, a 10 por segundo: el aspecto y, con tres
instantes seguidos en gris, el movimiento. El sonido entra como espectrograma a 100 instantes por segundo, para
que se distinga cada bote; una red pequeña lo resume a los mismos 10 por segundo. Encima se entrena una red
temporal que ve unos ±12 s. Los partidos sin sonido en disco también sirven: la red sabe cuándo le falta.

``eval --sin sonido`` y ``eval --sin imagen`` miden cuánto aporta cada cosa.

Etiquetas: los partidos corregidos en la pantalla «Puntos y sonido» (hasta donde estén revisados) y, en los
demás, los puntos que el 3D separó con seguridad. Lo que no se sabe no cuenta para entrenar.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

import rally_audio

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "rally"
FPS = 10
SOUND_FPS = 100
BANDS = 48
# Lo automático empieza con la bola ya en el aire y acaba en el último golpe; a mano se corta cuando se va a
# lanzar la bola y un poco después del final (medido en los 42 primeros puntos corregidos del partido 17).
START_SHIFT, END_SHIFT = -.6, .4
USE = {"imagen": True, "sonido": True}
DEV = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------- características

class Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        self.net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).eval()
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(3, 1, 1))
        self.register_buffer("std", torch.tensor([.229, .224, .225]).view(3, 1, 1))

    def forward(self, x):
        n = self.net
        x = (x.float() / 255 - self.mean) / self.std
        x = n.layer3(n.layer2(n.layer1(n.maxpool(n.relu(n.bn1(n.conv1(x)))))))
        return torch.cat([x.mean((2, 3)), n.layer4(x).mean((2, 3))], 1)


def frames_at(video: Path, fps: int):
    cap = cv2.VideoCapture(str(video))
    step = int(round(cap.get(cv2.CAP_PROP_FPS) / fps))
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if not ok:
                break
            yield cv2.cvtColor(cv2.resize(f, (384, 216), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        i += 1


@torch.inference_mode()
def extract(match_id: int, net: Backbone) -> None:
    out = DATA / "feat" / f"{match_id}.npy"
    if out.is_file():
        return
    feats, batch, prev = [], [], None

    def run(chunk, before, after):
        x = torch.from_numpy(np.stack(chunk)).to(DEV).permute(0, 3, 1, 2)
        g = x.float().mean(1)
        first = g[:1] if before is None else torch.from_numpy(before).to(DEV).float().mean(2)[None]
        last = g[-1:] if after is None else torch.from_numpy(after).to(DEV).float().mean(2)[None]
        motion = torch.stack([torch.cat([first, g[:-1]]), g, torch.cat([g[1:], last])], 1)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEV == "cuda"):
            f = torch.cat([net(x), net(motion)], 1)
        feats.append(f.float().cpu().numpy().astype(np.float16))

    for f in frames_at(DATA / "proxy" / f"{match_id}.mp4", FPS):
        if len(batch) == 128:
            run(batch, prev, f)
            prev, batch = batch[-1], []
        batch.append(f)
    if batch:
        run(batch, prev, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.concatenate(feats))


def extract_sound(match_id: int) -> str:
    out = DATA / "feat_sound" / f"{match_id}.npy"
    if out.is_file():
        return "listo"
    with sqlite3.connect(ROOT / "data" / "matches.db") as con:
        path = con.execute("SELECT video_path FROM matches WHERE id = ?", (match_id,)).fetchone()[0]
    video = rally_audio.source(match_id, path)
    if video is None:
        return "sin sonido"
    power = rally_audio.spectrum(rally_audio.samples(video))
    edges = np.geomspace(rally_audio.F_MIN, rally_audio.F_MAX, BANDS + 1) * rally_audio.WIN / rally_audio.RATE
    bands = np.stack([power[:, int(a):max(int(a) + 1, int(np.ceil(b)))].mean(1) for a, b in zip(edges, edges[1:])])
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.log(bands + 1e-6).astype(np.float16))
    return "listo"


def load_sound(match_id: int, n: int) -> np.ndarray | None:
    """[bandas, 10 n], normalizado por banda con el propio partido (cada sala suena distinto)."""
    path = DATA / "feat_sound" / f"{match_id}.npy"
    if not path.is_file() or not USE["sonido"]:
        return None
    a = np.load(path).astype(np.float32)
    a = ((a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-3)).clip(-4, 6)
    size = n * SOUND_FPS // FPS
    return np.pad(a, ((0, 0), (0, max(0, size - a.shape[1]))))[:, :size]


def available() -> list[int]:
    return sorted(int(p.stem) for p in (DATA / "feat").glob("*.npy"))


def load_x(match_id: int) -> np.ndarray:
    """Normalizado con el propio partido: así pesa menos cómo es cada pabellón y cada cámara."""
    x = np.load(DATA / "feat" / f"{match_id}.npy").astype(np.float32)
    return (x - x.mean(0)) / (x.std(0) + 1e-3)


# --------------------------------------------------------------------------- etiquetas

def score_changes(match_id: int) -> list[tuple[float, float]]:
    """(anterior, cambio) de cada cambio de marcador que es exactamente un punto."""
    with sqlite3.connect(ROOT / "data" / "matches.db") as con:
        events = json.loads(con.execute("SELECT events FROM matches WHERE id = ?", (match_id,)).fetchone()[0] or "[]")
    return [(a["t"], b["t"]) for a, b in zip(events, events[1:])
            if b["event"].startswith(("punto", "juego")) and b["t"] - a["t"] < 90]


def labels(match_id: int, n: int) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]], bool]:
    """(y, se sabe, puntos conocidos, corregido a mano)"""
    y, known, points = np.zeros(n, np.float32), np.zeros(n, bool), []
    manual = DATA / "cuts" / f"{match_id}.json"
    if manual.is_file():
        d = json.loads(manual.read_text(encoding="utf-8"))
        if d["reviewed_to"] > 0:
            known[:int(d["reviewed_to"] * FPS)] = True
            points = [(c["start"], c["end"]) for c in d["cuts"] if c["end"] <= d["reviewed_to"] + .5]
            for a, b in points:
                y[int(round(a * FPS)):int(round(b * FPS))] = 1
                for t in (a, b):
                    known[max(0, int((t - .1) * FPS)):int((t + .1) * FPS) + 1] = False
            return y, known, points, True
    auto = ROOT / "data" / "runs3d" / str(match_id) / "points.json"
    if auto.is_file():
        changes = score_changes(match_id)
        for p in json.loads(auto.read_text(encoding="utf-8"))["points"]:
            a, b = p["t_start"], p["t_end"]
            window = next(((s, e) for s, e in changes if s - .5 <= a and b <= e + .5), None)
            if p["flags"] or window is None or window[1] - b > 6:
                continue
            a, b = max(0.0, a + START_SHIFT), b + END_SHIFT
            points.append((a, b))
            known[int(max(0, window[0] + 1) * FPS):int(window[1] * FPS)] = True
            y[int(round(a * FPS)):int(round(b * FPS))] = 1
    # el instante exacto del borde es discutible: ahí no se castiga
    for a, b in points:
        for t in (a, b):
            known[max(0, int((t - .3) * FPS)):int((t + .3) * FPS)] = False
    return y, known, points, False


# --------------------------------------------------------------------------- red temporal

class Temporal(nn.Module):
    def __init__(self, dim: int, width: int = 128):
        super().__init__()
        self.inp = nn.Sequential(nn.Dropout(.4), nn.Conv1d(dim, width, 1), nn.GELU())
        self.ear = nn.Sequential(  # 100 por segundo -> 10 por segundo
            nn.Conv1d(BANDS, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.GELU(), nn.Dropout(.2),
            nn.Conv1d(64, 64, 5, padding=2), nn.GroupNorm(8, 64), nn.GELU(), nn.MaxPool1d(2),
            nn.Conv1d(64, 96, 5, padding=2), nn.GroupNorm(8, 96), nn.GELU(), nn.MaxPool1d(5), nn.Dropout(.2),
            nn.Conv1d(96, width, 1))
        self.missing = nn.Parameter(torch.zeros(2, width, 1))  # lo que se pone cuando falta la imagen o el sonido
        self.blocks = nn.ModuleList(nn.Sequential(
            nn.Conv1d(width, width, 3, padding=d, dilation=d), nn.GroupNorm(8, width), nn.GELU(), nn.Dropout(.2),
            nn.Conv1d(width, width, 1)) for d in (1, 2, 4, 8, 16, 32))
        self.out = nn.Conv1d(width, 1, 1)

    def forward(self, x, a, see, hear):
        """``see`` / ``hear``: 1 si ese ejemplo tiene imagen / sonido."""
        see, hear = see[:, None, None], hear[:, None, None]
        h = self.inp(x) * see + self.missing[0] * (1 - see)
        h = h + self.ear(a) * hear + self.missing[1] * (1 - hear)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h)[:, 0]


def fit(data: list[tuple], steps: int = 700, seed: int = 0) -> Temporal:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Temporal(data[0][0].shape[0]).to(DEV).train()
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, steps)
    size, k10 = 60 * FPS, SOUND_FPS // FPS
    weight = np.array([float(d[2].sum()) for d in data])
    for _ in range(steps):
        xs, ys, ks, sounds, see, hear = [], [], [], [], [], []
        for m in rng.choice(len(data), 16, p=weight / weight.sum()):
            x, y, k, a = data[m]
            i = int(rng.integers(0, max(1, x.shape[1] - size)))
            xs.append(x[:, i:i + size]), ys.append(y[i:i + size]), ks.append(k[i:i + size])
            sounds.append(a[:, i * k10:(i + size) * k10] if a is not None else torch.zeros(BANDS, size * k10, device=DEV))
            # a veces se le tapa una de las dos cosas: así aprende a usar ambas y aguanta si falta el sonido
            u = rng.random()
            hear.append(float(a is not None and u > .25))
            see.append(float(USE["imagen"] and (a is None or u < .85 or not USE["sonido"])))
        x, y, k = torch.stack(xs), torch.stack(ys), torch.stack(ks)
        flags = [torch.tensor(v, device=DEV) for v in (see, hear)]
        if not USE["imagen"]:  # sin imagen, un partido sin sonido no enseña nada
            k = k * flags[1][:, None]
        out = net(x, torch.stack(sounds), *flags)
        loss = (nn.functional.binary_cross_entropy_with_logits(out, y, reduction="none") * k).sum() / k.sum().clamp(1)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval()


@torch.inference_mode()
def probability(nets: list[Temporal], x: np.ndarray, a: np.ndarray | None) -> np.ndarray:
    t = torch.from_numpy(x.T)[None].to(DEV)
    s = torch.zeros(1, BANDS, len(x) * SOUND_FPS // FPS) if a is None else torch.from_numpy(a)[None]
    flags = [torch.tensor([float(v)], device=DEV) for v in (USE["imagen"], a is not None)]
    return torch.stack([torch.sigmoid(n(t, s.to(DEV), *flags))[0] for n in nets]).mean(0).cpu().numpy()


def segments(p: np.ndarray, thr: float = .5, gap: float = .8, shortest: float = 1.0) -> list[tuple[float, float, float]]:
    """(inicio, fin, seguridad) de cada tramo por encima del umbral."""
    p = np.convolve(np.pad(p, 2, mode="edge"), np.ones(5) / 5, "valid")
    out: list[list[int]] = []
    for i in np.flatnonzero(p > thr):
        if out and i - out[-1][1] <= gap * FPS:
            out[-1][1] = i
        else:
            out.append([i, i])
    return [(a / FPS, (b + 1) / FPS, float(p[a:b + 1].mean())) for a, b in out if (b + 1 - a) / FPS >= shortest]


# --------------------------------------------------------------------------- medida

def measure(found: list[tuple[float, float, float]], points: list[tuple[float, float]], known: np.ndarray) -> dict:
    lost, ds, de = 0, [], []
    for a, b in points:
        hit = [s for s in found if min(s[1], b) - max(s[0], a) > .5 * (b - a)]
        if not hit:
            lost += 1
            continue
        s = max(hit, key=lambda s: min(s[1], b) - max(s[0], a))
        ds.append(s[0] - a), de.append(s[1] - b)
    false = sum(1 for a, b, _ in found if known[int(a * FPS):int(b * FPS)].mean() > .8
                and not any(min(b, q) > max(a, p) for p, q in points))
    return dict(puntos=len(points), perdidos=lost, falsos=false, inicio=np.abs(ds), fin=np.abs(de))


def dataset(ids: list[int]) -> dict[int, tuple]:
    out = {}
    for m in ids:
        x = load_x(m)
        y, known, points, manual = labels(m, len(x))
        out[m] = (x, y, known, points, manual, load_sound(m, len(x)))
    return out


def tensors(d: tuple) -> tuple:
    return (torch.from_numpy(d[0].T).to(DEV), torch.from_numpy(d[1]).to(DEV),
            torch.from_numpy(d[2].astype(np.float32)).to(DEV), None if d[5] is None else torch.from_numpy(d[5]).to(DEV))


def confirmed(match_id: int, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Etiquetas para un partido sin corregir: los tramos seguros que el marcador confirma (uno, y solo uno,
    entre dos cambios seguidos y acabado poco antes del segundo)."""
    y, known, found = np.zeros(len(p), np.float32), np.zeros(len(p), bool), segments(p)
    for s, e in score_changes(match_id):
        inside = [x for x in found if s - 1 <= (x[0] + x[1]) / 2 <= e]
        if len(inside) == 1 and inside[0][2] > .85 and -.5 < e - inside[0][1] < 6:
            a, b, _ = inside[0]
            known[int((s + 1) * FPS):int(e * FPS)] = True
            y[int(a * FPS):int(b * FPS)] = 1
            for t in (a, b):
                known[max(0, int((t - .5) * FPS)):int((t + .5) * FPS)] = False
    return y, known


def learn(data: dict[int, tuple], skip: int | None = None, seeds: int = 2) -> list[Temporal]:
    """Entrena sin el partido ``skip``: primero con las etiquetas y luego también con lo que confirma el marcador."""
    base = [tensors(d) for m, d in data.items() if d[3] and m != skip]
    nets = [fit(base, seed=s) for s in range(seeds)]
    extra = []
    for m, d in data.items():
        if not d[3] and m != skip:
            y, known = confirmed(m, probability(nets, d[0], d[5]))
            if known.any():
                extra.append(tensors((d[0], y, known, None, None, d[5])))
    return [fit(base + extra, steps=1000, seed=s) for s in range(seeds)] if extra else nets


def evaluate(only: list[int]) -> None:
    data = dataset(available())
    for m in only or list(data):
        x, y, known, points, _, sound = data[m]
        p = probability(learn(data, skip=m), x, sound)
        found = segments(p)
        if points:
            r = measure(found, points, known)
            q = lambda v: f"{np.median(v):.1f} s (9 de cada 10 < {np.percentile(v, 90):.1f} s)" if len(v) else "-"
            print(f"partido {m:3d} sin verlo: {r['puntos']} puntos, {r['perdidos']} perdidos, {r['falsos']} falsos, "
                  f"error inicio {q(r['inicio'])}, fin {q(r['fin'])}, instantes mal {np.mean((p > .5) != (y > .5), where=known):.1%}", flush=True)
        else:  # sin etiquetas aún se puede comprobar: entre dos marcadores seguidos tiene que haber un punto
            ch = score_changes(m)
            n = [sum(1 for a, b, _ in found if s - 1 <= (a + b) / 2 <= e) for s, e in ch]
            print(f"partido {m:3d} por marcador: {len(ch)} cambios, con un tramo {n.count(1)}, con ninguno {n.count(0)}, "
                  f"con varios {sum(v > 1 for v in n)}; {len(found)} tramos en total", flush=True)


def train(only: list[int]) -> None:
    data = dataset(available())
    nets = learn(data, seeds=3)
    torch.save([n.state_dict() for n in nets], DATA / "rally.pt")
    (DATA / "pred").mkdir(exist_ok=True)
    for m in only or list(data):
        # con etiquetas automáticas se predice con redes que no han visto el partido: si no, sería copiarlas
        use = learn(data, skip=m) if data[m][3] and not data[m][4] else nets
        found = segments(probability(use, data[m][0], data[m][5]))
        cuts = [dict(start=round(a, 2), end=round(b, 2), confidence=round(c, 3),
                     source="red" if c > .85 else "duda") for a, b, c in found]
        # un punto suma una vez: si antes del bueno hay otro tramo, suele ser un saque a la red que se repite
        for s, e in score_changes(m):
            inside = [c for c in cuts if s < (c["start"] + c["end"]) / 2 <= e and c["source"] == "red"]
            for c in inside[:-1]:
                c["source"] = "duda"
        (DATA / "pred" / f"{m}.json").write_text(json.dumps(cuts), encoding="utf-8")
        print(f"partido {m}: {len(cuts)} puntos propuestos, {sum(c['source'] == 'duda' for c in cuts)} dudosos", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["features", "sound", "eval", "train"])
    ap.add_argument("ids", nargs="*", type=int)
    ap.add_argument("--sin", choices=["sonido", "imagen"], help="mide el modelo sin una de las dos cosas")
    args = ap.parse_args()
    if args.sin:
        USE[args.sin] = False
    if args.what == "features":
        net = Backbone().to(DEV)
        for m in args.ids or sorted(int(p.stem) for p in (DATA / "proxy").glob("*.mp4") if "." not in p.stem):
            extract(m, net)
            print(m, "imagen lista, sonido", extract_sound(m), flush=True)
    elif args.what == "sound":
        for m in args.ids or available():
            print(m, extract_sound(m), flush=True)
    else:
        {"eval": evaluate, "train": train}[args.what](args.ids)
