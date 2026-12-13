"""Place players in the calibrated table frame and fit physical 3D ball flights to the 2D detections."""
import sys, json, cv2, numpy as np
from scipy.optimize import least_squares

SP = sys.argv[1]  # scratchpad
cam = json.load(open(f'{SP}/ball/cam.json'))
K = np.array(cam['K']); rvec = np.array(cam['rvec']); tvec = np.array(cam['tvec'])
R, _ = cv2.Rodrigues(rvec); Cpos = (-R.T @ tvec).ravel()
poses = json.load(open(f'{SP}/pose/poses.json'))
P = poses['players']; N = poses['n']; FPS = poses['fps']
cands = {int(k): v for k, v in json.load(open(f'{SP}/ball/cands.json')).items()}
W, H = 3840, 2160

def project(X):
    X = np.atleast_2d(X)
    return cv2.projectPoints(X.astype(float), rvec, tvec, K, None)[0].reshape(-1, 2)

def ray_floor(u, v, y=0.0):
    d = R.T @ np.linalg.inv(K) @ np.array([u, v, 1.0])
    s = (y - Cpos[1]) / d[1]
    return Cpos + s * d

# ---------------- players in table frame ----------------
FEET = [27, 28, 29, 30, 31, 32]
players = {}
for name, frames in P.items():
    out = [None] * N
    hip_img = np.array([np.mean(np.array(f['img'])[[23, 24]], 0) if f else [np.nan, np.nan] for f in frames])
    cut = N
    for i in range(1, N):
        if np.isfinite(hip_img[i]).all() and np.isfinite(hip_img[i - 1]).all() and abs(hip_img[i, 0] - hip_img[i - 1, 0]) > 0.08:
            cut = i; break
    world = np.full((N, 33, 3), np.nan); foot = np.full((N, 3), np.nan)
    for i, f in enumerate(frames[:cut]):
        if not f: continue
        pc = np.array(f['world'])[:, :3]           # camera-aligned, hip centred (x right, y down, z forward)
        pw = (R.T @ pc.T).T                          # rotate into table frame (y up)
        world[i] = pw
        im = np.array(f['img']) * [W, H]
        lo = FEET[int(np.argmax(im[FEET, 1]))]       # lowest foot point in the image touches the floor
        foot[i] = ray_floor(*im[lo]) - pw[lo] * [1, 0, 1]
    # smooth root positions and joints
    def sm(a, k):
        b = a.copy()
        for i in range(N):
            if np.isfinite(a[i]).all():
                lo_, hi_ = max(0, i - k), min(N, i + k + 1)
                b[i] = np.nanmean(a[lo_:hi_], 0)
        return b
    foot = sm(foot, 6); world = sm(world, 2)
    for i in range(N):
        if np.isfinite(world[i]).all() and np.isfinite(foot[i]).all():
            p = world[i] + [foot[i][0], 0, foot[i][2]]
            p[:, 1] -= p[FEET, 1].min()
            out[i] = p
    players[name] = out
    print(name, 'mean floor pos', np.nanmean(foot, 0).round(2))

def bat(name, k):
    p = players[name][k]
    if p is None: return None
    hand = (p[18] + p[20]) / 2
    d = hand - p[14]; d /= np.linalg.norm(d)
    return p[16] + d * 0.17

# ---------------- ball candidates not on the bodies ----------------
BODY = [[11, 12], [11, 23], [12, 24], [23, 24], [23, 25], [25, 27], [24, 26], [26, 28], [11, 13], [12, 14]]
def on_body(k, x, y):
    for f in (P['rojo'][k], P['negro'][k]):
        if not f: continue
        im = np.array(f['img']) * [W, H]
        for a, b in BODY:
            A, B = im[a], im[b]; AB = B - A; t = np.clip(np.dot([x, y] - A, AB) / max(1e-6, AB @ AB), 0, 1)
            if np.linalg.norm(A + t * AB - [x, y]) < 50: return True
        if np.linalg.norm(im[0] - [x, y]) < 80: return True
    return False
C = {k: np.array([c[:2] for c in v if not on_body(k, c[0], c[1])]).reshape(-1, 2) for k, v in cands.items()}

# ---------------- physics ----------------
G = 9.81; KD = 0.14; R_BALL = 0.02; TOP = 0.76 + R_BALL
def simulate(p0, v0, n, e=0.88, mu=0.8, stop_net=False, sub=12):
    p, v = np.array(p0, float), np.array(v0, float); out = [p.copy()]; bounces = []
    dt = 1 / FPS / sub
    for k in range(n - 1):
        for _ in range(sub):
            sp = np.linalg.norm(v)
            a = np.array([0, -G, 0]) - KD * sp * v
            pn = p + v * dt; vn = v + a * dt
            if pn[1] < TOP and p[1] >= TOP and abs(pn[0]) < 0.7625 and abs(pn[2]) < 1.37 and vn[1] < 0:
                pn[1] = TOP; vn = np.array([vn[0] * mu, -vn[1] * e, vn[2] * mu]); bounces.append(pn.copy())
            p, v = pn, vn
        out.append(p.copy())
    return np.array(out), bounces

def residuals(params, f0, fs, obs, e_fixed=None):
    p0, v0 = params[:3], params[3:6]
    tr, _ = simulate(p0, v0, fs[-1] - f0 + 1)
    pr = project(tr[np.array(fs) - f0])
    return (pr - obs).ravel()

def fit_flight(name, f0, f1, p0_guess, aim, rng, tries=400, gate=22, fixed_start=None):
    frames = [k for k in range(f0, f1 + 1) if k in C and len(C[k])]
    best = None
    for t in range(tries):
        p0 = p0_guess + rng.normal(0, 0.08, 3)
        T = (f1 - f0) / FPS
        tgt = aim + rng.normal(0, [0.4, 0.25, 0.4])
        v0 = (tgt - p0) / max(T, 0.05); v0[1] += 0.5 * G * T * rng.uniform(0.3, 1.4)
        tr, _ = simulate(p0, v0, f1 - f0 + 1)
        pr = project(tr)
        d = [];
        for k in frames:
            dd = np.linalg.norm(C[k] - pr[k - f0], axis=1).min(); d.append(dd)
        d = np.array(d); score = np.sum(np.minimum(d, gate * 2)) - 30 * np.sum(d < gate)
        if best is None or score < best[0]: best = (score, p0, v0)
    _, p0, v0 = best
    x = np.r_[p0, v0]
    for it in range(4):  # ICP-style refinement
        tr, _ = simulate(x[:3], x[3:], f1 - f0 + 1); pr = project(tr)
        fs, obs = [], []
        for k in frames:
            dd = np.linalg.norm(C[k] - pr[k - f0], axis=1); j = dd.argmin()
            if dd[j] < gate * (2.5 - 0.4 * it): fs.append(k); obs.append(C[k][j])
        if len(fs) < 4: break
        r = least_squares(residuals, x, args=(f0, fs, np.array(obs)), loss='soft_l1', f_scale=6)
        x = r.x
    tr, bounces = simulate(x[:3], x[3:], f1 - f0 + 1); pr = project(tr)
    errs = [np.linalg.norm(C[k] - pr[k - f0], axis=1).min() for k in fs]
    print(f'{name}: frames {f0}-{f1}, inliers {len(fs)}/{len(frames)}, median err {np.median(errs):.1f}px, '
          f'speed {np.linalg.norm(x[3:]):.1f} m/s, start {x[:3].round(2)}, bounces {[b.round(2).tolist() for b in bounces]}')
    return dict(f0=f0, f1=f1, pts=tr, inl=fs)

rng = np.random.default_rng(1)
segs = json.loads(sys.argv[2])
res = []
for s in segs:
    hitter = s.get('hitter'); f0 = s['f0']
    if 'start' in s: p0 = np.array(s['start'])
    else:
        b = bat(hitter, f0); p0 = b if b is not None else np.array(s['fallback'])
    r = fit_flight(s['name'], f0, s['f1'], p0, np.array(s['aim']), rng)
    r['name'] = s['name']; res.append(r)

# save
outp = dict(fps=FPS, n=N, players={k: [None if p is None else [int(round(v * 1000)) for v in p.reshape(-1)] for p in v] for k, v in players.items()},
            ball=[None] * N)
for r in res:
    for k in range(r['f0'], r['f1'] + 1):
        outp['ball'][k] = [int(round(v * 1000)) for v in r['pts'][k - r['f0']]]
json.dump(outp, open(f'{SP}/ball/scene.json', 'w'), separators=(',', ':'))
# overlay for checking
im = cv2.imread(f'{SP}/ball/ref.png')
for k, c in C.items():
    for x, y in c: cv2.circle(im, (int(x), int(y)), 4, (120, 120, 120), -1)
cols = [(0, 255, 255), (255, 0, 255), (0, 255, 0), (255, 255, 0), (0, 0, 255), (255, 128, 0)]
for r, col in zip(res, cols):
    pr = project(r['pts']).astype(int)
    cv2.polylines(im, [pr], False, col, 3)
    for k in r['inl']:
        x, y = C[k][np.linalg.norm(C[k] - pr[k - r['f0']], axis=1).argmin()]
        cv2.circle(im, (int(x), int(y)), 9, col, 2)
    cv2.putText(im, r['name'], tuple(pr[0] + [10, -10]), 0, 1.5, col, 4)
cv2.imwrite(f'{SP}/ball/fit.jpg', cv2.resize(im[300:1900, 0:3400], (2125, 1000)))
