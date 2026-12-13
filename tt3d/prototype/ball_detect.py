"""Find small, bright, fast-moving blobs (ball candidates) in each frame."""
import sys, json, cv2, numpy as np

video, out_json, f0, f1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
S = 2  # work at half resolution
cap = cv2.VideoCapture(video)
frames = []
i = 0
while True:
    ok, fr = cap.read()
    if not ok or i > f1 + 3:
        break
    if i >= f0 - 3:
        frames.append(cv2.resize(fr, None, fx=1 / S, fy=1 / S, interpolation=cv2.INTER_AREA))
    i += 1
G = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int16) for f in frames]
res = {}
for k in range(3, len(frames) - 3):
    g = G[k]
    # moving in both directions: differs from frame k-2 and k+2
    d = np.minimum(np.abs(g - G[k - 2]), np.abs(g - G[k + 2]))
    hsv = cv2.cvtColor(frames[k], cv2.COLOR_BGR2HSV)
    bright = (hsv[..., 2] > 150) & ((hsv[..., 1] < 70) | ((hsv[..., 0] < 25) & (hsv[..., 1] > 120)))  # white or orange
    m = ((d > 25) & bright).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = []
    for j in range(1, n):
        x, y, w, h, a = st[j]
        if 6 <= a <= 220 and max(w, h) <= 3.2 * max(1, min(w, h)) and max(w, h) <= 30:
            c.append([round(float(cen[j][0]) * S, 1), round(float(cen[j][1]) * S, 1), int(a)])
    res[f0 - 3 + k] = c
json.dump(res, open(out_json, 'w'))
print('frames', len(res), 'mean candidates', np.mean([len(v) for v in res.values()]))
