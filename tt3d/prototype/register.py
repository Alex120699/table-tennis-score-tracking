"""Homography from every frame to the reference frame (background features, players masked)."""
import sys, json, cv2, numpy as np

video, poses_json, out_json, REF = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
poses = json.load(open(poses_json))['players']
S = 0.5
cap = cv2.VideoCapture(video)
W, H = 3840, 2160
orb = cv2.ORB_create(6000)

def mask_for(k):
    m = np.full((int(H * S), int(W * S)), 255, np.uint8)
    for p in poses.values():
        f = p[k] if k < len(p) else None
        if not f: continue
        im = np.array(f['img']) * [W * S, H * S]
        x0, y0 = im.min(0) - 80 * S * 2; x1, y1 = im.max(0) + 80 * S * 2
        cv2.rectangle(m, (int(x0), int(y0)), (int(x1), int(y1)), 0, -1)
    m[int(0.55 * H * S):, int(0.82 * W * S):] = 0  # umpire
    return m

frames = []
while True:
    ok, fr = cap.read()
    if not ok: break
    frames.append(cv2.cvtColor(cv2.resize(fr, None, fx=S, fy=S), cv2.COLOR_BGR2GRAY))
kr, dr = orb.detectAndCompute(frames[REF], mask_for(REF))
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
Hs = {}
prev = np.eye(3)
for k, g in enumerate(frames):
    kp, d = orb.detectAndCompute(g, mask_for(k))
    m = bf.knnMatch(d, dr, k=2)
    good = [a for a, b in (x for x in m if len(x) == 2) if a.distance < 0.75 * b.distance]
    if len(good) < 30:
        Hs[k] = prev.tolist(); continue
    src = np.float32([kp[a.queryIdx].pt for a in good]) / S
    dst = np.float32([kr[a.trainIdx].pt for a in good]) / S
    Hm, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
    Hs[k] = Hm.tolist(); prev = Hm
    if k % 40 == 0:
        c = cv2.perspectiveTransform(np.float32([[[W / 2, H / 2]]]), Hm)[0, 0]
        print(k, len(good), int(inl.sum()), 'center maps to', c.round(1))
json.dump(Hs, open(out_json, 'w'))
