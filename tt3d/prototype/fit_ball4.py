"""Bounce-anchored reconstruction: bounce points from image rays on the table plane, ballistic arcs in between."""
import sys, json, runpy, cv2, numpy as np
from scipy.optimize import least_squares
SP = sys.argv[1]; sys.argv = ['x', SP, '[]']
g = runpy.run_path(f'{SP}/fit_ball.py')
simulate, project, C, players, FPS, N = g['simulate'], g['project'], g['C'], g['players'], g['FPS'], g['N']
K, R, Cpos = g['K'], g['R'], g['Cpos']
G = 9.81; KD = 0.14
T = {min(map(int, t)): {int(k): np.array(v) for k, v in t.items()} for t in json.load(open(f'{SP}/ball/tracks.json')) if len(t) >= 6}
def ray(u, v):
    d = R.T @ np.linalg.inv(K) @ np.array([u, v, 1.0]); return d / np.linalg.norm(d)
def on_plane(u, v, y=0.78):
    d = ray(u, v); return Cpos + (y - Cpos[1]) / d[1] * d

def fly(p0, v0, n, sub=12, sign=1):
    """free flight (no bounce) for n frames, forwards or backwards in time"""
    p, v = np.array(p0, float), np.array(v0, float); out = [p.copy()]; dt = sign / FPS / sub
    for _ in range(n):
        for _ in range(sub):
            a = np.array([0, -G, 0]) - KD * np.linalg.norm(v) * v
            p = p + v * dt; v = v + a * dt
        out.append(p.copy())
    return np.array(out), v

def shoot(p0, p1, n):
    """velocity at p0 so that free flight reaches p1 after n frames"""
    t = n / FPS; v = (p1 - p0) / t; v[1] += 0.5 * G * t
    r = least_squares(lambda v: fly(p0, v, n)[0][-1] - p1, v); return r.x

def err(tr, f0, obs):
    fs = [f for f in sorted(obs) if 0 <= f - f0 < len(tr)]
    if not fs: return np.array([0.0])
    return np.linalg.norm(project(tr[np.array(fs) - f0]) - np.array([obs[f] for f in fs]), axis=1)

def fit_into_bounce(obs, fb, B):
    """unknown depth of the first observed point; arc must land on bounce point B at frame fb"""
    fa = min(obs); u, v = obs[fa]; d = ray(u, v)
    def res(s):
        p0 = Cpos + s[0] * d; vv = shoot(p0, B, fb - fa)
        tr, _ = fly(p0, vv, fb - fa); return err(tr, fa, obs)
    best = min(np.linspace(2.5, 9, 40), key=lambda s: np.sum(res([s]) ** 2))
    s = least_squares(res, [best]).x[0]
    p0 = Cpos + s * d; vv = shoot(p0, B, fb - fa); tr, _ = fly(p0, vv, fb - fa)
    return fa, p0, vv, tr

def fit_free(p_prior, sig, f0, obs, n, v_guess=None):
    """arc with start near p_prior (sigma per axis) and unknown velocity, fitted to obs"""
    fs = sorted(obs); f1 = max(fs); sig = np.broadcast_to(np.array(sig, float), (3,))
    def res(x):
        tr, _ = fly(x[:3], x[3:], f1 - f0); return np.r_[err(tr, f0, obs) / 4.0, (x[:3] - p_prior) / sig]
    if v_guess is None:
        v_guess = (on_plane(*obs[f1], y=p_prior[1]) - p_prior) / ((f1 - f0) / FPS); v_guess[1] += 0.5 * G * (f1 - f0) / FPS
    best = None
    for s in np.linspace(0.6, 1.6, 6):
        r = least_squares(res, np.r_[p_prior, v_guess * s], loss='soft_l1', f_scale=3)
        if best is None or r.cost < best.cost: best = r
    x = best.x; tr, _ = fly(x[:3], x[3:], n); return x[:3], x[3:], tr

def fit_from_point(p0, f0, obs, n):
    """arc from known point p0 at f0 with unknown velocity, fitted to obs"""
    fs = sorted(obs)
    def res(v):
        tr, _ = fly(p0, v, max(fs) - f0); return err(tr, f0, obs)
    f1 = max(fs); guess = (on_plane(*obs[f1], y=p0[1]) - p0) / ((f1 - f0) / FPS); guess[1] += 0.5 * G * (f1 - f0) / FPS
    v = least_squares(res, guess, loss='soft_l1', f_scale=5).x
    tr, _ = fly(p0, v, n); return v, tr

bat = g['bat']
ball = [None] * N; report = []
def put(f0, tr):
    for i, p in enumerate(tr):
        if 0 <= f0 + i < N: ball[f0 + i] = p
def rep(name, f0, tr, obs, extra=''):
    e = err(tr, f0, obs); report.append(f'{name:12s} frames {f0}-{f0 + len(tr) - 1}  obs {len(obs):2d}  median {np.median(e):5.1f}px  max {e.max():5.1f}px {extra}')

# ---------- serve ----------
S_obs_a = {330: [2353, 1055], 331: [2325, 1073], 332: [2297, 1093], 333: [2272, 1112], 334: [2242, 1135]}
B1 = on_plane(2216, 1138); fB1 = 335
fA0 = 326; SA = {k: np.array(v, float) for k, v in S_obs_a.items()}
def res_a(p):
    v = shoot(p, B1, fB1 - fA0); tr, _ = fly(p, v, fB1 - fA0)
    return np.r_[err(tr, fA0, SA) / 4.0, (p - np.array([0.55, 0.9, -1.6])) / 0.35]
pA = least_squares(res_a, np.array([0.55, 0.9, -1.6])).x; _ = shoot(pA, B1, fB1 - fA0); trA, _v = fly(pA, _, fB1 - fA0)
B2 = on_plane(1482, 1293); fB2 = 361
obsB = {k: v for k, v in T[334].items() if k >= 336}
vB = shoot(B1, B2, fB2 - fB1); trB, vin = fly(B1, vB, fB2 - fB1)
obsC = {362: np.array([1452, 1301]), 364: np.array([1396, 1230]), 366: np.array([1337, 1211]), 367: np.array([1308, 1203])}
RBAT = bat('rojo', 378)
def res_c(v):
    tr, _ = fly(B2, v, 378 - fB2); return np.r_[err(tr, fB2, obsC) / 4.0, (tr[-1] - RBAT) / 0.2]
vC = least_squares(res_c, shoot(B2, RBAT, 378 - fB2)).x; trC, _ = fly(B2, vC, 377 - fB2)
put(fA0, trA); put(fB1, trB); put(fB2, trC)
net_h = trB[np.argmin(np.abs(trB[:, 2]))][1]
rep('serve', fA0, trA, S_obs_a, f'contact {trA[0].round(2)} speed {np.linalg.norm(_):.1f}')
rep('  over net', fB1, trB, obsB, f'height at net {net_h:.3f} m (tape 0.915)')
rep('  to red', fB2, trC, obsC, f'bounces {B1.round(2)} {B2.round(2)}')

# ---------- return ----------
obsR = T[384]; fRB = 398; RB = on_plane(*obsR[fRB])
OR1 = {k: v for k, v in obsR.items() if k < fRB}
def res_r(p):
    v = shoot(p, RB, fRB - 378); tr, _ = fly(p, v, fRB - 378)
    return np.r_[err(tr, 378, OR1) / 4.0, (p - (trC[-1] + RBAT) / 2) / 0.2]
pR = least_squares(res_r, RBAT).x; trR1, _ = fly(pR, shoot(pR, RB, fRB - 378), fRB - 378)
NBAT = bat('negro', 416); OR2 = {k: v for k, v in obsR.items() if k > fRB and k <= 416}
def res_r2(v):
    tr, _ = fly(RB, v, 416 - fRB); return np.r_[err(tr, fRB, OR2) / 4.0, (tr[-1] - NBAT) / 0.25]
vR2 = least_squares(res_r2, shoot(RB, NBAT, 416 - fRB), loss='soft_l1', f_scale=3).x; trR2, _ = fly(RB, vR2, 416 - fRB)
put(378, trR1); put(fRB, trR2)
print('red bat', RBAT.round(2), 'serve end', trC[-1].round(2), 'black bat', NBAT.round(2)); rep('return', 378, trR1, {k: v for k, v in obsR.items() if k < fRB}, f'contact {trR1[0].round(2)}  bounce {RB.round(2)}')
rep('  to black', fRB, trR2, {k: v for k, v in obsR.items() if k > fRB and k <= 416})

# ---------- third ball -> net ----------
obs3 = {**{k: v for k, v in T[419].items() if k <= 424 and v[0] > 2000}, 426: np.array([1952, 1050])}
p3, v3, tr3 = fit_free(trR2[-1], 0.25, 416, obs3, 13)
# stop where it reaches the net plane
iz = int(np.argmin(np.abs(tr3[:, 2]))); tr3 = tr3[:iz + 1]
put(416, tr3); fN = 416 + iz
rep('third ball', 416, tr3, obs3, f'speed {np.linalg.norm(v3):.1f} m/s, reaches net at frame {fN}, height {tr3[-1][1]:.3f} m')

# ---------- after the net ----------
obsN = {430: [1680, 1130], 432: [1592, 1102], 434: [1480, 1062], 436: [1380, 1030], 438: [1248, 1010], 440: [1140, 998], 442: [1040, 998]}
obsN = {k: np.array(v, float) for k, v in obsN.items()}
pn = tr3[-1].copy(); pn[1] = min(pn[1], 0.93); pn[2] = 0.0
pN, vN, trN = fit_free(pn, [0.3, 0.05, 0.03], fN, obsN, 466 - fN, v_guess=np.array([-1.0, 1.0, 3.0]))
# stop if it hits the floor
fl = np.where(trN[:, 1] < 0.02)[0]; trN = trN[:fl[0] + 1] if len(fl) else trN
put(fN, trN)
on_table = [p for p in trN if abs(p[0]) < .7625 and abs(p[2]) < 1.37 and p[1] < 0.8]
rep('after net', fN, trN, obsN, f'speed {np.linalg.norm(vN):.1f} m/s, lands on table: {bool(on_table)}, last {trN[-1].round(2)}')

# ---------- toss ----------
obsT = {k: v for k, v in T[302].items()}
hand = players['negro'][300][15]
def res_t(x):
    p0 = Cpos + x[0] * ray(*obsT[302]); tr, _ = fly(p0, x[1:], 12); return np.r_[err(tr, 302, obsT), (p0[2] - hand[2]) / 0.3 * 3]
x = least_squares(res_t, [5.0, 0, -1, 0]).x
p0 = Cpos + x[0] * ray(*obsT[302])
up, _ = fly(p0, x[1:], 302 - 284, sign=-1); dn, _ = fly(p0, x[1:], 326 - 302)
trT = np.vstack([up[::-1][:-1], dn]); put(284, trT[:-1])
rep('toss', 284, trT, obsT, f'apex {trT[:, 1].max():.2f} m')
print('\n'.join(report))

out = dict(fps=FPS, n=N, players={k: [None if q is None else [int(round(v * 1000)) for v in q.reshape(-1)] for q in v] for k, v in players.items()},
           ball=[None if p is None else [int(round(c * 1000)) for c in p] for p in ball],
           events=dict(serve=326, bounce1=fB1, bounce2=fB2, ret=378, bounce3=fRB, third=416, net=fN),
           bounces=[[round(c, 3) for c in B] for B in (B1, B2, RB)])
json.dump(out, open(f'{SP}/ball/scene.json', 'w'), separators=(',', ':'))
im = cv2.imread(f'{SP}/ball/ref.png')
pts = [(k, p) for k, p in enumerate(ball) if p is not None]
pr = project(np.array([p for _, p in pts])).astype(int)
for (k, _), q in zip(pts, pr): cv2.circle(im, tuple(q), 5, (0, 255, 255), -1)
for o in [S_obs_a, obsB, obsC, obsR, obs3, obsN, obsT]:
    for v in o.values(): cv2.circle(im, tuple(np.array(v).astype(int)), 11, (255, 0, 255), 2)
cv2.imwrite(f'{SP}/ball/fit.jpg', cv2.resize(im[300:1900, 0:3400], (2125, 1000)))
