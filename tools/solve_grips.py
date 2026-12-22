"""Solves finger poses so the skinned hand really touches what it holds, without sinking into it.
Reads hand.bin/hand.json, writes poses.json: joint angles (degrees, order Y X Z, on top of the rest pose) and where the object sits in the wrist frame.
Usage: python3 solve_grips.py assets_dir"""
import sys, json, numpy as np
from scipy.optimize import least_squares
A = sys.argv[1]; J = json.load(open(f'{A}/hand.json')); B = open(f'{A}/hand.bin', 'rb').read(); n = J['nv']; o = 0
def rd(t, k):
    global o; a = np.frombuffer(B, t, k, o); o += a.nbytes; return a
P = J['lo'] + rd('<u2', n * 3).reshape(-1, 3) / 65535 * (np.array(J['hi']) - J['lo']); rd('<u2', n * 2); rd('i1', n * 3); JI = rd('u1', n * 4).reshape(-1, 4).astype(int); WT = rd('u1', n * 4).reshape(-1, 4) / 255
def qm(q): x, y, z, w = np.array(q) / np.linalg.norm(q); return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
NB = len(J['names']); par = J['parent']; R0 = [qm(q) for q in J['quat']]; T0 = np.array(J['pos']); CH = J['chain']; F = ['thumb', 'index', 'middle', 'ring', 'pinky']; W = 24
Lr = {k: R0[par[k]].T @ R0[k] for k in range(24)}; Lt = {k: R0[par[k]].T @ (T0[k] - T0[par[k]]) for k in range(24)}; order = [k for f in F for k in CH[f]]
rx = lambda a: np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]); ry = lambda a: np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]); rz = lambda a: np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
rng = np.random.RandomState(1); hand = np.where((P[:, 2] < .0))[0]; sub = rng.choice(hand, 2600, replace=False); ps, js, ws = P[sub], JI[sub], WT[sub]; dom = js[np.arange(len(sub)), ws.argmax(1)]; full = hand
FL = {k: f for f in F for k in CH[f]}
# parameters (degrees): thumb cmc x y z, mp x, ip x; each finger: mcp flex, mcp spread, pip, dip
PK = ['tx', 'ty', 'tz', 't1', 't2'] + [f + s for f in F[1:] for s in ('m', 'a', 'p', 'd')]
def fk(d):
    r = np.radians(d); E = {}; E[CH['thumb'][0]] = ry(r[1]) @ rx(r[0]) @ rz(r[2]); E[CH['thumb'][1]] = rx(r[3]); E[CH['thumb'][2]] = rx(r[4])
    for i, f in enumerate(F[1:]):
        m, a, p, q = r[5 + 4 * i:9 + 4 * i]; c = CH[f]; E[c[1]] = ry(a) @ rx(-m); E[c[2]] = rx(-p); E[c[3]] = rx(-q)
        if f in ('ring', 'pinky'): E[c[0]] = rx(-m * (.05 if f == 'ring' else .10))
    WR = {W: R0[W]}; WTt = {W: T0[W]}
    for k in order: b = par[k]; WTt[k] = WTt[b] + WR[b] @ Lt[k]; WR[k] = WR[b] @ Lr[k] @ E.get(k, np.eye(3))
    M = np.zeros((NB, 3, 4)); M[:, :3, :3] = np.eye(3)
    for k in order: D = WR[k] @ R0[k].T; M[k, :, :3] = D; M[k, :, 3] = WTt[k] - D @ T0[k]
    return M, WTt
def skin(M, p, j, w): return sum(w[:, k, None] * (np.einsum('nij,nj->ni', M[j[:, k], :, :3], p) + M[j[:, k], :, 3]) for k in range(4))
def segd(a, b, c, d):      # closest distance between two segments (sampled)
    t = np.linspace(0, 1, 9)[:, None]; x = a + (b - a) * t; y = c + (d - c) * t; return np.sqrt(((x[:, None] - y[None]) ** 2).sum(2).min())
RIM_R, ALPHA = .195, np.radians(50)
def sdf(kind, r, q):
    if kind == 'cyl': return np.hypot(q[:, 1], q[:, 2]) - r
    if kind == 'sphere': return np.linalg.norm(q, axis=1) - r
    if kind == 'torus': rad = np.array([0, np.sin(ALPHA), -np.cos(ALPHA)]); nn = np.array([0, np.cos(ALPHA), np.sin(ALPHA)]); v = q + RIM_R * rad; h = v @ nn; pl = v - h[:, None] * nn; return np.hypot(np.linalg.norm(pl, axis=1) - RIM_R, h) - r
RAD = J['radius']
def solve(name, kind, r, d0, c0, ang0, touch, soft=.0011, free=(1, 1, 1, 1, 1, 1), lim=None, wreg=1., thumb=None):
    d0 = np.array(d0, float); x0 = np.concatenate([d0, np.array(c0) * 1e3, ang0]); free = np.array(free, float)
    lo = np.array([-45, -45, -60, -20, -5] + [-15, -14, 0, 0] * 4 + [-60, -90, -140, -60, -60, -60], float); hi = np.array([60, 60, 60, 60, 85] + [95, 14, 112, 78] * 4 + [60, 30, 20, 60, 60, 60], float); 
    for i, (l, h) in (lim or {}).items(): lo[i], hi[i] = l, h      # tighter joint limits for this grip
    x0 = np.clip(x0, lo + .01, hi - .01)
    fing = [[(CH[f][i], CH[f][i + 1]) for i in range(1, len(CH[f]) - 1)] for f in F]; groups = [np.where(dom == k)[0] for k in touch]
    def parts(x, p=ps, j=js, w=ws):
        M, T = fk(x[:25 - 4]); s = skin(M, p, j, w); a = np.radians(x[24:27]); O = ry(a[1]) @ rx(a[0]) @ rz(a[2]); c = x[21:24] / 1e3; return sdf(kind, r, (s - c) @ O), T, M
    def cost(x):
        s, T, _ = parts(x); res = [np.minimum(s + soft, 0) * 900]; res.append(np.array([np.sort(s[g])[:4].mean() + soft * .5 for g in groups]) * np.array([t[1] for t in touch.items()]) * 420)
        res.append((x[:21] - d0) * .010 * wreg); res.append((x[21:27] - x0[21:27]) * np.where(free > 0, .012, 30)); q = x[5:21].reshape(4, 4); res.append((q[:, 3] - .62 * q[:, 2]) * .022); res.append(np.diff(q[:, 0]) * .016); res.append(np.diff(q[:, 2]) * .010); res.append(q[:, 1] * .03)
        col = []; rd_ = lambda f, i: RAD[F[f]][min(i, len(RAD[F[f]]) - 1)]
        for a, b in ((0, 1), (0, 2), (1, 2), (2, 3), (3, 4)):
            for i, (k, k2) in enumerate(fing[a]):
                for m, (l, l2) in enumerate(fing[b]):
                    if a and i != m: continue
                    if a and i == 0: continue
                    col.append(min(segd(T[k], T[k2], T[l], T[l2]) - (rd_(a, i) + rd_(b, m)) * .94, 0) * 700)
        if thumb is not None: a = np.radians(x[24:27]); O = ry(a[1]) @ rx(a[0]) @ rz(a[2]); tp = (T[CH['thumb'][3]] - x[21:24] / 1e3) @ O; res.append((tp / (r + .009) - np.array(thumb)) * np.array([1.2, 2.6, 2.6])) # where the thumb tip closes the grip
        res.append(np.array(col)); return np.concatenate(res)
    best = least_squares(cost, x0, bounds=(lo, hi), max_nfev=45, diff_step=2e-4, x_scale=np.r_[np.ones(21) * 10, np.ones(3) * 4, np.ones(3) * 8]); x = best.x
    s, T, _ = parts(x, P[full], JI[full], WT[full]); dm = JI[full][np.arange(len(full)), WT[full].argmax(1)]
    print(name, 'cost %.2f' % best.cost, 'deepest %.2f mm' % (s.min() * 1e3), {J['names'][k].replace('-finger-phalanx', '').replace('phalanx-', ''): round(float(s[dm == k].min() * 1e3), 1) for k in touch}); print('   ', dict(zip(PK, x[:21].round(0).astype(int).tolist())), 'c', x[21:24].round(1), 'a', x[24:27].round(1))
    return dict(kind=kind, r=r, j=x[:21].round(2).tolist(), c=(x[21:24] / 1e3).round(5).tolist(), a=x[24:27].round(2).tolist())
bones = lambda *s: {CH[f][i]: w for f, i, w in s}
allf = bones(*[(f, i, w) for f in F[1:] for i, w in ((1, .7), (2, 1), (3, 1.2))], ('thumb', 1, .6), ('thumb', 2, 1.2)); palm = {24: .0}
out = {}
if __name__ == '__main__':
    fist = [12, 8, 0, 22, 30] + [62, 0, 78, 48] * 4
    out['rim'] = solve('rim', 'torus', .0145, fist, [0, -.034, -.076], [0, 17, -8], {**allf, CH['middle'][0]: .8, CH['index'][0]: .5, CH['pinky'][0]: .6}, wreg=.8, thumb=[1.5, -.45, .9])
    out['bottle'] = solve('bottle', 'cyl', .0312, [20, 30, -15, 20, 25] + [48, 0, 52, 34] * 4, [0, -.050, -.072], [0, 8, -6], {**allf, CH['middle'][0]: .9, CH['index'][0]: .7, CH['pinky'][0]: .6, CH['thumb'][1]: .9}, free=(0, 1, 1, 1, 1, 1), thumb=[1, -.55, .85], lim={0: (-30, 40), 1: (-30, 40), 2: (-35, 35), 3: (-5, 38), 4: (0, 48), 25: (-5, 14)})   # a full hand round the body, thumb across the front
    out['knob'] = solve('knob', 'sphere', .027, [6, 14, 10, 12, 18] + [38, 0, 42, 26] * 4, [.004, -.047, -.082], [0, 0, 0], {**bones(('index', 2, .8), ('index', 3, 1), ('middle', 2, .8), ('middle', 3, 1), ('ring', 3, .8), ('thumb', 2, 1)), CH['middle'][0]: .8}, free=(1, 1, 1, 0, 0, 0))
    out['pull'] = solve('pull', 'sphere', .018, [16, 6, 16, 18, 30] + [46, 0, 56, 34] * 4, [.022, -.048, -.115], [0, 0, 0], bones(('index', 3, 1.2), ('middle', 3, 1.2), ('index', 2, .6), ('thumb', 2, 1.4)), free=(1, 1, 1, 0, 0, 0))
    out['relax'] = dict(kind='none', r=0, j=[4, 4, 4, 10, 14] + [16, 1, 24, 14, 20, 0, 28, 17, 25, 0, 32, 20, 30, -3, 34, 22], c=[0, -.05, -.08], a=[0, 0, 0]); out['open'] = dict(kind='none', r=0, j=[-6, -2, 0, 2, 6] + [6, 3, 14, 8, 8, 0, 16, 9, 10, -2, 18, 10, 12, -6, 20, 12], c=[0, -.05, -.08], a=[0, 0, 0])
    json.dump(out, open(f'{A}/poses.json', 'w'))
