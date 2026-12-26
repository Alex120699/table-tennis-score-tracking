"""Red que mira los recortes de un golpe y dice si es derecha, revés o no es un golpe.

    tt3d\\.venv\\Scripts\\python.exe strokes_net.py eval    # deja fuera un partido cada vez y mide
    tt3d\\.venv\\Scripts\\python.exe strokes_net.py train   # entrena con todos → data/strokes/strokes_v1.pt

Etiquetas: las del usuario (``labels.json``) mandan sobre las automáticas (``agentes/consenso.json``).
A quien es zurdo se le da la vuelta a la imagen, así la red solo tiene que aprender diestros.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

OUT = Path(__file__).parent / "data" / "strokes"
COLS, ROWS, SIZE = 6, 3, 224
KINDS = ("derecha", "reves", "descartado")
FRAMES, EPOCHS, BATCH = 11, 14, 8
DEV = "cuda"


def labels() -> dict[str, int]:
    auto = json.loads((OUT / "agentes" / "consenso.json").read_text(encoding="utf-8"))
    out = {k: "FB?".index(v["label"]) for k, v in auto.items() if v["label"] in "FB?"}
    mine = OUT / "labels.json"
    if mine.is_file():
        for k, v in json.loads(mine.read_text(encoding="utf-8")).items():
            if v in KINDS:
                out[k] = KINDS.index(v)
            else:  # "aire" y "acabado": el gesto es de verdad pero no es un golpe del punto; no enseña nada
                out.pop(k, None)
    return out


def load(hit: dict) -> np.ndarray:
    img = cv2.imread(str(OUT / "clips" / f"{hit['id']}.jpg"))[:, :, ::-1]
    x = img.reshape(ROWS, SIZE, COLS, SIZE, 3).transpose(0, 2, 1, 3, 4).reshape(-1, SIZE, SIZE, 3)
    return x[:, :, ::-1].copy() if hit["hand"] == "L" else x.copy()


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50
        self.body = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        self.body.fc = nn.Identity()
        self.proj = nn.Sequential(nn.Dropout(0.4), nn.Linear(2048, 192), nn.GELU())
        self.time = nn.Sequential(nn.Conv1d(192, 192, 3, padding=1), nn.GELU(), nn.Dropout(0.3), nn.Conv1d(192, 192, 3, padding=1), nn.GELU())
        self.head = nn.Linear(384, 3)
        for m in (self.body.conv1, self.body.bn1, self.body.layer1):
            m.requires_grad_(False)

    def train(self, mode: bool = True):
        super().train(mode)
        for m in self.body.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):   # B,T,3,H,W
        b, t = x.shape[:2]
        z = self.proj(self.body(x.flatten(0, 1).contiguous(memory_format=torch.channels_last))).view(b, t, -1).transpose(1, 2)
        z = self.time(z)
        return self.head(torch.cat([z.mean(2), z.amax(2)], 1))


MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 1, 3, 1, 1)


def prepare(x: torch.Tensor, start: list[int], augment: bool) -> torch.Tensor:
    """uint8 B,18,H,W,3 → B,FRAMES,3,H,W normalizado; el aumento es el mismo en todo el clip."""
    x = torch.stack([c[s:s + FRAMES] for c, s in zip(x, start)]).to(DEV).permute(0, 1, 4, 2, 3).float() / 255
    if augment:
        b = len(x)
        r = lambda lo, hi, *s: torch.rand(b, *s, device=DEV) * (hi - lo) + lo
        zoom, a = r(0.75, 1.1), r(-0.12, 0.12)
        theta = torch.stack([torch.stack([zoom * a.cos(), -zoom * a.sin(), r(-0.12, 0.12)], 1),
                             torch.stack([zoom * a.sin(), zoom * a.cos(), r(-0.12, 0.12)], 1)], 1)
        grid = F.affine_grid(theta.repeat_interleave(FRAMES, 0), (b * FRAMES, 3, SIZE, SIZE), align_corners=False)
        x = F.grid_sample(x.flatten(0, 1), grid, align_corners=False).view_as(x)
        x = (x * r(0.75, 1.25, 1, 3, 1, 1) * r(0.8, 1.2, 1, 1, 1, 1)).clamp(0, 1)   # color: que no aprenda la camiseta ni la goma
        gray = x.mean(2, keepdim=True)
        x = torch.where(r(0, 1, 1, 1, 1, 1) < 0.25, gray.expand_as(x), x)
    return (x - MEAN) / STD


def fit(clips: torch.Tensor, y: torch.Tensor, seed: int = 0) -> Net:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net().to(DEV, memory_format=torch.channels_last)
    body = [p for p in net.body.parameters() if p.requires_grad]
    head = [p for n, p in net.named_parameters() if not n.startswith("body.")]
    opt = torch.optim.AdamW([{"params": body}, {"params": head}], weight_decay=0.02)
    steps = EPOCHS * (len(y) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [5e-5, 1e-3], total_steps=steps, pct_start=0.15)
    weight = (len(y) / (3 * torch.bincount(y, minlength=3).float())).sqrt().to(DEV)
    for epoch in range(EPOCHS):
        net.train()
        total = 0.0
        order = rng.permutation(len(y))
        for i in range(len(y) // BATCH):
            k = torch.from_numpy(order[i * BATCH:(i + 1) * BATCH])
            x = prepare(clips[k], rng.integers(2, 8, len(k)).tolist(), True)   # el golpe (casilla 10) cae en distintos sitios
            with torch.autocast("cuda", torch.bfloat16):
                loss = F.cross_entropy(net(x).float(), y[k].to(DEV), weight, label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        if epoch % 4 == 1 or epoch == EPOCHS - 1:
            print(f"  época {epoch + 1}/{EPOCHS}: {total / (len(y) // BATCH):.3f}", flush=True)
    return net.eval()


@torch.no_grad()
def predict(net: Net, clips: torch.Tensor) -> np.ndarray:
    out = []
    for i in range(0, len(clips), 16):
        c = clips[i:i + 16]
        p = 0
        for s in (3, 5, 7):
            with torch.autocast("cuda", torch.bfloat16):
                p = p + net(prepare(c, [s] * len(c), False)).float().softmax(1) / 3
        out.append(p.cpu().numpy())
    return np.concatenate(out)


def main(mode: str) -> None:
    lab = labels()
    hits = [h for h in json.loads((OUT / "index.json").read_text(encoding="utf-8")) if (OUT / "clips" / f"{h['id']}.jpg").is_file()]
    clips = torch.from_numpy(np.stack([load(h) for h in hits]))
    y = np.array([lab.get(h["id"], -1) for h in hits], np.int64)
    match = np.array([h["match"] for h in hits])
    if mode == "train":
        use = np.flatnonzero(y >= 0)
        net = fit(clips[use], torch.from_numpy(y[use]))
        torch.save(net.state_dict(), OUT / "strokes_v1.pt")
        return
    pred = np.zeros((len(hits), 3))
    for m in np.unique(match):
        tr, te = np.flatnonzero((match != m) & (y >= 0)), np.flatnonzero(match == m)
        net = fit(clips[tr], torch.from_numpy(y[tr]))
        pred[te] = predict(net, clips[te])
        t = y[te]
        fb = (t == 0) | (t == 1)
        side = pred[te][:, :2].argmax(1)
        base = max(np.mean(t[fb] == 0), np.mean(t[fb] == 1))
        print(f"partido {m}: derecha/revés {np.sum(side[fb] == t[fb])}/{fb.sum()} = {np.mean(side[fb] == t[fb]):.1%} (decir siempre lo más común: {base:.1%});"
              f" no-golpes encontrados {np.sum(pred[te][t == 2].argmax(1) == 2)}/{np.sum(t == 2)}, golpes tomados por no-golpe {np.sum(pred[te][fb].argmax(1) == 2)}", flush=True)
        del net
        torch.cuda.empty_cache()
    fb = (y == 0) | (y == 1)
    ok = pred[:, :2].argmax(1) == y
    print(f"TOTAL derecha/revés {ok[fb].sum()}/{fb.sum()} = {ok[fb].mean():.1%}")
    who = np.array([h["name"] for h in hits])
    serve = np.array([bool(h["serve"]) for h in hits])
    for name in np.unique(who):
        print(f"  {name}: {ok[fb & (who == name)].mean():.1%} de {np.sum(fb & (who == name))}")
    print(f"  saques {ok[fb & serve].mean():.1%} · resto {ok[fb & ~serve].mean():.1%}")
    (OUT / "pred_imagen.json").write_text(json.dumps({h["id"]: [round(float(v), 3) for v in p] for h, p in zip(hits, pred)}), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "eval")
