"""Link ball candidates into smooth tracks, ignoring blobs on the players' bodies."""
import sys, json, numpy as np

cands = {int(k): v for k, v in json.load(open(sys.argv[1])).items()}
poses = json.load(open(sys.argv[2]))['players']
W, H = 3840, 2160
BODY = [[11, 12], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [11, 13], [12, 14], [0, 11], [0, 12]]

def on_body(k, x, y):
    for p in poses.values():
        f = p[k] if k < len(p) else None
        if not f:
            continue
        im = np.array(f['img']) * [W, H]
        for a, b in BODY:
            A, B = im[a], im[b]; AB = B - A; t = np.clip(np.dot([x, y] - A, AB) / max(1e-6, AB @ AB), 0, 1)
            if np.linalg.norm(A + t * AB - [x, y]) < 55:
                return True
        if np.linalg.norm(im[0] - [x, y]) < 90:  # head
            return True
    return False

C = {k: [c for c in v if not on_body(k, c[0], c[1])] for k, v in cands.items()}
ks = sorted(C)
used = set(); tracks = []

def nearest(k, p, r):
    best, bi = r, None
    for i, c in enumerate(C.get(k, [])):
        if (k, i) in used: continue
        d = np.hypot(c[0] - p[0], c[1] - p[1])
        if d < best: best, bi = d, i
    return bi

for k in ks[1:-1]:
    for i, c in enumerate(C[k]):
        if (k, i) in used: continue
        # seed: a triple k-1, k, k+1 with nearly constant velocity
        best = None
        for a, pa in enumerate(C.get(k - 1, [])):
            for b, pb in enumerate(C.get(k + 1, [])):
                if (k - 1, a) in used or (k + 1, b) in used: continue
                v = np.hypot(pb[0] - pa[0], pb[1] - pa[1]) / 2
                if v < 4 or v > 260: continue
                acc = np.hypot(pa[0] + pb[0] - 2 * c[0], pa[1] + pb[1] - 2 * c[1])
                if acc < 8 and (best is None or acc < best[0]): best = (acc, a, b)
        if not best: continue
        tr = {k - 1: C[k - 1][best[1]][:2], k: c[:2], k + 1: C[k + 1][best[2]][:2]}
        for direction in (1, -1):
            kk = k + 2 * direction
            while True:
                p1, p2 = np.array(tr[kk - direction]), np.array(tr[kk - 2 * direction])
                pred = 2 * p1 - p2; r = 14 + 0.25 * np.linalg.norm(p1 - p2)
                j = nearest(kk, pred, r)
                if j is None:
                    # allow one missed frame
                    pred2 = 3 * p1 - 2 * p2; j2 = nearest(kk + direction, pred2, r * 1.5)
                    if j2 is None: break
                    tr[kk] = list((p1 + pred2) / 2); kk += direction; j = j2
                tr[kk] = C[kk][j][:2]; used.add((kk, j)); kk += direction
        if len(tr) >= 6:
            for kk in (k - 1, k, k + 1): pass
            used.update({(k - 1, best[1]), (k, i), (k + 1, best[2])})
            tracks.append({int(a): [round(b[0], 1), round(b[1], 1)] for a, b in sorted(tr.items())})
tracks.sort(key=lambda t: min(t))
for t in tracks:
    f = sorted(t); print(f[0], '-', f[-1], len(t), t[f[0]], '->', t[f[-1]])
json.dump(tracks, open(sys.argv[3], 'w'))
