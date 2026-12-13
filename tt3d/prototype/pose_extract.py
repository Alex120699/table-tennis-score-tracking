import sys, json, cv2, numpy as np
import mediapipe as mp

video, out_json, out_dbg = sys.argv[1], sys.argv[2], sys.argv[3]
cap = cv2.VideoCapture(video)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS)

# initial regions of interest (fractions of the frame)
players = {
    'rojo':  dict(roi=[0.00, 0.05, 0.45, 1.00]),
    'negro': dict(roi=[0.50, 0.05, 0.80, 0.75]),
}
for p in players.values():
    p['pose'] = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1,
                                       min_detection_confidence=0.3)
    p['frames'] = []

dbg = cv2.VideoWriter(out_dbg, cv2.VideoWriter_fourcc(*'mp4v'), fps, (W // 3, H // 3))
i = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    small = cv2.resize(frame, (W // 3, H // 3))
    for name, p in players.items():
        x0, y0, x1, y1 = p['roi']
        X0, Y0, X1, Y1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
        crop = cv2.cvtColor(frame[Y0:Y1, X0:X1], cv2.COLOR_BGR2RGB)
        r = p['pose'].process(crop)
        rec = None
        if r.pose_world_landmarks:
            wl = [[l.x, l.y, l.z, l.visibility] for l in r.pose_world_landmarks.landmark]
            il = [[(X0 + l.x * (X1 - X0)) / W, (Y0 + l.y * (Y1 - Y0)) / H] for l in r.pose_landmarks.landmark]
            rec = dict(world=wl, img=il)
            xs = [q[0] for q in il]; ys = [q[1] for q in il]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            hw = max((max(xs) - min(xs)) * 0.85, 0.12); hh = max((max(ys) - min(ys)) * 0.75, 0.25)
            p['roi'] = [max(0, cx - hw), max(0, cy - hh), min(1, cx + hw), min(1, cy + hh)]
            for q in il:
                cv2.circle(small, (int(q[0] * W / 3), int(q[1] * H / 3)), 3,
                           (0, 0, 255) if name == 'rojo' else (0, 255, 0), -1)
        X0, Y0, X1, Y1 = [int(v * s / 3) for v, s in zip(p['roi'], (W, H, W, H))]
        cv2.rectangle(small, (X0, Y0), (X1, Y1), (255, 255, 0), 1)
        p['frames'].append(rec)
    dbg.write(small)
    i += 1
dbg.release()
json.dump(dict(fps=fps, n=i, players={k: v['frames'] for k, v in players.items()}), open(out_json, 'w'))
for k, v in players.items():
    print(k, sum(f is not None for f in v['frames']), '/', i)
