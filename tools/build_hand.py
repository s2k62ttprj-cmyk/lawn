"""Builds the first-person hand and forearm used by the game.
Input : the MIT-licensed generic-hand/left.glb from @webxr-input-profiles/assets (25-joint WebXR skeleton).
Output: hand.bin / hand.json (skinned mesh) and skin_albedo / skin_normal / skin_orm webp maps.
Usage : python3 build_hand.py left.glb outdir [texture size]"""
import sys, json, struct, numpy as np
from collections import defaultdict
from PIL import Image
from scipy import ndimage as nd
from scipy.spatial import cKDTree
SRC, OUT, TS = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2048
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
gauss = lambda x, s: np.exp(-(x / s) ** 2)

# ---- load -------------------------------------------------------------------------------------
d = open(SRC, 'rb').read(); n = struct.unpack('<I', d[12:16])[0]; j = json.loads(d[20:20 + n]); b = d[28 + n:]
CT = {5121: 'u1', 5123: '<u2', 5126: '<f4'}; NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
def acc(i):
    a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]; t = np.dtype(CT[a['componentType']]); c = NC[a['type']]
    return np.frombuffer(b, t, a['count'] * c, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, c)
pr = j['meshes'][0]['primitives'][0]; A = pr['attributes']
P0, UV0, J0, W0 = (acc(A[k]).astype(float) for k in ('POSITION', 'TEXCOORD_0', 'JOINTS_0', 'WEIGHTS_0')); I = acc(pr['indices']).reshape(-1, 3).astype(int)
nodes = [j['nodes'][k] for k in j['skins'][0]['joints']]; names = [x['name'] for x in nodes]
def quat(q): x, y, z, w = np.array(q) / np.linalg.norm(q); return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
Rw, Tw = quat(nodes[24]['rotation']), np.array(nodes[24]['translation'])
# Everything below lives in the wrist frame: -Z towards the fingers, +Y back of the hand, +X towards the thumb (left hand).
loc = lambda p: (p - Tw) @ Rw
P0 = loc(P0); BR = [Rw.T @ quat(x['rotation']) for x in nodes]; BT = [Rw.T @ (np.array(x['translation']) - Tw) for x in nodes]
FINGERS = ['thumb', 'index', 'middle', 'ring', 'pinky']
def chain(f): return [names.index(f'{f}-{s}' if f == 'thumb' else f'{f}-finger-{s}') for s in (['metacarpal', 'phalanx-proximal', 'phalanx-distal', 'tip'] if f == 'thumb' else ['metacarpal', 'phalanx-proximal', 'phalanx-intermediate', 'phalanx-distal', 'tip'])]
CH = {f: chain(f) for f in FINGERS}
# bones: 0..24 WebXR joints, 25 foreB (wrist end of the forearm), 26 foreA (elbow end)
FB, FA, NB = 25, 26, 27

# ---- weld, drop the wrist cap, grow a forearm ---------------------------------------------------
u, first, inv = np.unique(np.round(P0, 6), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); V = u.copy()
Wt = np.zeros((len(V), NB)); 
for k in range(4): np.add.at(Wt, (inv[first], J0[first, k].astype(int)), W0[first, k])
Wt = np.zeros((len(V), NB)); 
for vi, src in enumerate(first):
    for k in range(4): Wt[vi, int(J0[src, k])] += W0[src, k]
F = inv[I]; UF = UV0[I].copy(); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); fn /= np.linalg.norm(fn, axis=1)[:, None] + 1e-12
zmax = V[:, 2].max(); uc = UF.mean(1); cap = (uc[:, 0] > .16) & (uc[:, 0] < .30) & (uc[:, 1] > .12) & (uc[:, 1] < .22)   # its own UV island
F, UF = F[~cap], UF[~cap]; UF = UF * .775 + .003         # hand islands use the top-left 78 % of the atlas
cnt = defaultdict(int)
for t in F:
    for a, c in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])): cnt[(a, c)] += 1
nxt = {c: a for (a, c) in cnt if (c, a) not in cnt}      # directed boundary, reversed so new faces face outwards
s = next(iter(nxt)); loop = [s]
while nxt[loop[-1]] != s: loop.append(nxt[loop[-1]])
loop = np.array(loop); L = len(loop); print('cap faces', cap.sum(), 'wrist loop', L, 'z', V[loop, 2].min(), V[loop, 2].max())
c0 = V[loop].mean(0); ang = np.unwrap(np.arctan2(V[loop, 1] - c0[1], V[loop, 0] - c0[0])); arc = (ang - ang[0]) / (2 * np.pi); arc = np.abs(arc)
RINGS = 13; ZEND = .262; rows = [loop]; z0 = V[loop, 2].copy(); newV = []; newW = []; nv = len(V)
def fore_shape(z, a):       # half-extents of a forearm (m) from wrist to just below the elbow, with muscle bellies
    t = np.clip((z - .02) / (ZEND - .02), 0, 1); w = np.interp(t, [0, .2, .5, .8, 1], [.0282, .0290, .0375, .0445, .0450]); h = np.interp(t, [0, .2, .5, .8, 1], [.0200, .0218, .0305, .0385, .0400])
    x, y = np.cos(a) * w, np.sin(a) * h; bel = ss(.25, .75, t); x = x + .0045 * bel * np.clip(np.cos(a), 0, 1) ** 2; y = y - .0035 * bel * np.clip(-np.sin(a), 0, 1) ** 2; return x, y
for r in range(1, RINGS + 1):
    t = r / RINGS; z = z0 + (ZEND - z0) * t; x, y = fore_shape(z, ang); k = ss(0, .22, t); cy = c0[1] * (1 - t) + (-.004) * t; cx = c0[0] * (1 - t) + .0 * t
    ox, oy = V[loop, 0] - c0[0], V[loop, 1] - c0[1]; gx = np.interp(t, [0, 1], [1, 1.5]); newV.append(np.stack([cx + (ox * gx) * (1 - k) + x * k, cy + (oy * gx) * (1 - k) + y * k, z], 1)); rows.append(np.arange(nv, nv + L)); nv += L
V = np.vstack([V] + newV); Wt = np.vstack([Wt, np.zeros((L * RINGS, NB))])
fz = lambda z: np.clip((z - .018) / (ZEND - .018), 0, 1); uvR = lambda k, r: np.array([.792 + .2 * (arc[k] if k < L else 1.), .01 + .975 * r / RINGS]); nf, nu = [], []
arcs = np.append(arc, 1.)
for r in range(RINGS):
    for k in range(L):
        k1 = (k + 1) % L; a, c, e, f = rows[r][k], rows[r][k1], rows[r + 1][k], rows[r + 1][k1]; q = lambda kk, rr: [.792 + .2 * arcs[kk], .01 + .975 * rr / RINGS]
        nf += [[a, c, f], [a, f, e]]; nu += [[q(k, r), q(k + 1, r), q(k + 1, r + 1)], [q(k, r), q(k + 1, r + 1), q(k, r + 1)]]
F = np.vstack([F, nf]); UF = np.vstack([UF, nu])
# forearm weights: hand -> foreB across the wrist crease, foreB -> foreA along the arm (spreads pronation like real skin)
k = ss(-.020, .024, V[:, 2]); wr = Wt[:, 24].copy(); isnew = np.arange(len(V)) >= len(u); wr[isnew] = 1; Wt[:, 24] = wr * (1 - k); Wt[:, FB] = wr * k * (1 - ss(.05, .23, V[:, 2])); Wt[:, FA] = wr * k * ss(.05, .23, V[:, 2])

# ---- Loop subdivision -----------------------------------------------------------------------------
def subdivide(V, F, UF, Wt):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1); opp = np.concatenate([F[:, 2], F[:, 0], F[:, 1]]); E, ei = np.unique(e, axis=0, return_inverse=True); ei = ei.ravel(); X = np.hstack([V, Wt])
    ec = np.bincount(ei); so = np.zeros((len(E), X.shape[1])); np.add.at(so, ei, X[opp]); mid = X[E[:, 0]] + X[E[:, 1]]; interior = (ec == 2)[:, None]; en = np.where(interior, .375 * mid + .125 * so, .5 * mid)
    deg = np.bincount(E.ravel(), minlength=len(V)); ns = np.zeros_like(X); np.add.at(ns, E[:, 0], X[E[:, 1]]); np.add.at(ns, E[:, 1], X[E[:, 0]]); be = E[ec == 1]; bs = np.zeros_like(X); np.add.at(bs, be[:, 0], X[be[:, 1]]); np.add.at(bs, be[:, 1], X[be[:, 0]]); onb = np.bincount(be.ravel(), minlength=len(V)) > 0
    beta = np.where(deg == 3, 3 / 16, 3 / (8 * np.maximum(deg, 1)))[:, None]; nx = (1 - deg[:, None] * beta) * X + beta * ns; nx[onb] = (.75 * X + .125 * bs)[onb]; Xn = np.vstack([nx, en]); m = len(V); nF = len(F); a, b_, c = ei[:nF] + m, ei[nF:2 * nF] + m, ei[2 * nF:] + m
    F2 = np.concatenate([np.stack([F[:, 0], a, c], 1), np.stack([a, F[:, 1], b_], 1), np.stack([c, b_, F[:, 2]], 1), np.stack([a, b_, c], 1)]); ua, ub, uc = (UF[:, 0] + UF[:, 1]) / 2, (UF[:, 1] + UF[:, 2]) / 2, (UF[:, 2] + UF[:, 0]) / 2
    U2 = np.concatenate([np.stack([UF[:, 0], ua, uc], 1), np.stack([ua, UF[:, 1], ub], 1), np.stack([uc, ub, UF[:, 2]], 1), np.stack([ua, ub, uc], 1)]); return Xn[:, :3], F2, U2, Xn[:, 3:]
def normals(V, F): f = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); N = np.zeros_like(V); [np.add.at(N, F[:, k], f) for k in range(3)]; return N / (np.linalg.norm(N, axis=1)[:, None] + 1e-15)
for _ in range(2): V, F, UF, Wt = subdivide(V, F, UF, Wt)
N = normals(V, F)

# ---- anatomy: features defined on the skeleton, evaluated at any skin point -----------------------
def frame(k, p): return (p - BT[k]) @ BR[k]             # x lateral, y dorsal, -z distal
rng = np.random.RandomState(7)
def vnoise(p, f, sd=0):   # value noise in 3-D
    q = p * f + 100 + sd * 17.3; i = np.floor(q).astype(int); t = q - i; t = t * t * (3 - 2 * t); T = np.random.RandomState(sd).rand(64, 64, 64); r = 0
    for a in (0, 1):
        for b2 in (0, 1):
            for c in (0, 1): r = r + T[(i[..., 0] + a) % 64, (i[..., 1] + b2) % 64, (i[..., 2] + c) % 64] * (t[..., 0] if a else 1 - t[..., 0]) * (t[..., 1] if b2 else 1 - t[..., 1]) * (t[..., 2] if c else 1 - t[..., 2])
    return r
def seg(p, a, c):        # distance to segment and parameter along it
    ab = c - a; t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1); return np.linalg.norm(p - (a + t[..., None] * ab), axis=-1), t
def polyd(p, pts): d = np.full(p.shape[:-1], 9.); tt = d.copy(); [np.copyto(tt, (i + t) / (len(pts) - 1), where=q < d) or np.copyto(d, np.minimum(d, q)) for i in range(len(pts) - 1) for q, t in [seg(p, np.array(pts[i]), np.array(pts[i + 1]))]]; return d, tt
def ray_len(k, k2): return np.linalg.norm(BT[k2] - BT[k])
MC = {f: BT[CH[f][1]] for f in FINGERS}
top = cKDTree(V)
def smooth(l, n=14):
    from scipy.interpolate import CubicSpline
    l = np.array(l); t = np.linspace(0, 1, len(l)); return [tuple(q) for q in CubicSpline(t, l)(np.linspace(0, 1, n))]
def surf(x, z):           # point on the back of the hand/forearm above (x, z)
    c = (np.abs(V[:, 0] - x) < .004) & (np.abs(V[:, 2] - z) < .004) & (N[:, 1] > .2); return np.array([x, V[c, 1].max() if c.any() else .012, z])
vein = [[(.004, .18), (.001, .12), (.006, .06), (.004, .02), (-.004, -.02), (-.013, -.05), (-.019, -.075)], [(-.004, -.02), (.007, -.045), (.012, -.07)], [(.02, .16), (.022, .10), (.019, .05), (.022, .015), (.018, -.02), (.019, -.05), (.022, -.075)], [(.007, -.045), (.003, -.065), (-.002, -.083)], [(-.018, .15), (-.02, .09), (-.015, .04), (-.017, .0), (-.022, -.03), (-.029, -.055)], [(.022, .10), (.010, .085), (.004, .06)], [(-.013, -.05), (-.022, -.045), (-.026, -.04)]]
veins = [[surf(x, z) + np.array([.0012 * np.sin(z * 260 + i), 0, 0]) for x, z in v] for i, v in enumerate(vein)]
def anatomy(p, nrm):
    """Returns broad sculpt (m), fine relief (m) and masks at skin points p with normals nrm."""
    S = np.zeros(len(p)); H = np.zeros(len(p)); M = {k: np.zeros(len(p)) for k in ('nail', 'lunula', 'free', 'fold', 'crease', 'vein', 'knuckle', 'pad', 'tip', 'groove')}
    dors = ss(-.15, .5, nrm[:, 1]); palm = ss(.1, -.55, nrm[:, 1]); handz = p[:, 2]
    dd = np.stack([np.min([seg(p, BT[CH[f][i]], BT[CH[f][i + 1]])[0] for i in range(1, len(CH[f]) - 1)], 0) for f in FINGERS]); who = dd.argmin(0); wob = vnoise(p, 420, 3) - .5
    for fi, f in enumerate(FINGERS):
        ch = CH[f]; mine = who == fi; th = f == 'thumb'
        for ji, k in enumerate(ch[1:-1]):       # knuckle joints: MCP, PIP, DIP
            q = frame(k, p); r = [.0125, .0088, .0076][ji] if not th else [.0118, .0098][ji]; near = np.linalg.norm(q, axis=1) < .026; dn = ss(-.1, .55, (nrm @ BR[k])[:, 1]); pn = ss(.05, -.55, (nrm @ BR[k])[:, 1]); m = mine & near
            x, z = q[:, 0], q[:, 2]
            if ji == 0 and not th:              # MCP: rounded head with soft valleys beside it
                g = np.exp(-(x / .0085) ** 2 - ((z - .001) / .0115) ** 2) * dors * near; S += .0021 * g; M['knuckle'] += g * .8
                for o, a in ((-.005, .8), (0, 1), (.0045, .7)): H -= .00011 * a * gauss(z - o - .0011 * np.sin(x * 420) - wob * .0022, .0006) * gauss(x, .0085) * dors * near
                M['crease'] += .25 * g * (vnoise(p, 700, 5) > .62)
            else:
                g = np.exp(-(x / (r * .95)) ** 2 - (z / .0062) ** 2) * dn * m; S += (.00085 if ji == 1 or th else .0005) * g; M['knuckle'] += g
                S -= .00055 * np.exp(-((z - .0125) / .006) ** 2) * dn * m     # waist behind the joint
                n_l = 7 if ji == 1 or th else 4; sp = .00165 if n_l == 7 else .0013
                for li in range(n_l):
                    o = (li - (n_l - 1) / 2) * sp; cv = o * (1 + (x / r) ** 2 * 1.3) + wob * .0016 + .0003 * np.sin(x * 900 + li * 2.1); w = gauss(z - cv, .00034) * ss(r * 1.15, r * .35, np.abs(x)) * dn * m; amp = 1 - .10 * abs(li - (n_l - 1) / 2); H -= .00034 * amp * w; M['crease'] += .8 * amp * w
                for o, a in (((-.0009, 1), (.0011, .8)) if ji == 1 or th else ((0, 1),)):   # flexion creases on the palm side
                    w = gauss(z - o + .0004 * np.sin(x * 500), .00042) * pn * m; H -= .00034 * a * w; M['crease'] += .8 * a * w; S -= .0006 * gauss(z - o, .0022) * pn * m
        for ji, (k, k2) in enumerate(zip(ch[1:-1], ch[2:])):   # finger pads bulge between creases
            q = frame(k, p); ln = ray_len(k, k2) * (1.25 if ji == len(ch) - 3 else 1); pn = ss(.1, -.7, (nrm @ BR[k])[:, 1]); g = np.exp(-((q[:, 2] + ln * .5) / (ln * .33)) ** 2) * pn * mine; S += (.0010 if ji == len(ch) - 3 else .0007) * g; M['pad'] += g
        # nail
        k, kt = ch[-2], ch[-1]; q = frame(k, p); nn = nrm @ BR[k]; ln = ray_len(k, kt); tipz = -(frame(k, p[mine]) [:, 2].min()) if mine.any() else .02; r = np.percentile(np.abs(q[mine & (q[:, 2] < -ln * .4) & (q[:, 2] > -ln * .9), 0]), 98)
        L_ = tipz * (.50 if not th else .54); zf = -(tipz - .0021); zc = zf + L_; hw = r * (.80 if not th else .84); z = q[:, 2] - .0; x = q[:, 0]; t = (z - zf) / L_       # t: 0 free edge, 1 cuticle
        sx = np.abs(x) / hw; edge_c = zc - .0030 * (1 - np.sqrt(np.clip(1 - np.clip(sx, 0, 1) ** 2.6, 0, 1))); edge_f = zf + .0016 * np.clip(sx, 0, 1.3) ** 2.2; dt = np.minimum.reduce([(1 - sx) * hw, edge_c - z, z - edge_f]); up = ss(.12, .34, nn[:, 1]); d_in = np.where(mine & (nn[:, 1] > .1), dt, -.01)
        nail = ss(-.00010, .00016, d_in) * up; M['nail'] += nail; M['free'] += nail * ss(edge_f + .0010, edge_f + .0004, z + (vnoise(p, 900, 14) - .5) * .0005); M['lunula'] += nail * ss(.0, .0009, z - (edge_c - .0030 - .0010 * (1 - sx ** 2))) * (.85 if th or f in ('index', 'middle') else .45)
        near = ss(-.0030, -.0003, d_in) * (1 - nail) * up * (q[:, 2] > edge_f - .0002); H += .00030 * near; M['fold'] += near; H -= .00030 * gauss(d_in + .00012, .00022) * up * mine; M['groove'] += gauss(d_in + .00010, .00026) * up * mine
        H += nail * (.00016 + .000010 * np.sin(x * 9000 + 2 * vnoise(p, 900, 9)) + .00003 * vnoise(p, 500, 8)); H += .00016 * gauss(z - edge_c - .0004, .0004) * up * mine * (sx < 1.05)       # plate, ridges, cuticle
        M['tip'] += ss(-ln * .2, -tipz, q[:, 2]) * mine
        if not th:                               # extensor tendon from knuckle to wrist
            a, c = surf(MC[f][0], MC[f][2] + .008), surf(MC[f][0] * .38 + .003, .004); ds, t2 = seg(p * [1, .3, 1], a * [1, .3, 1], c * [1, .3, 1]); S += .00085 * gauss(ds, .0024) * dors * (1 - .65 * t2) * ss(0, .08, t2)
    for a, c in (('index', 'middle'), ('middle', 'ring'), ('ring', 'pinky')):
        a, c = (MC[a] + MC[c]) / 2, (MC[a] + MC[c]) / 4; ds, t2 = seg(p * [1, .2, 1], a * [1, .2, 1], (c * [1, 1, .3]) * [1, .2, 1]); S -= .0011 * gauss(ds, .0045) * dors * ss(1, .3, t2)
    for i, v in enumerate(veins):
        ds, t2 = polyd(p, v); w = .0017 - .0004 * t2; g = gauss(ds, w) * dors * (.55 + .45 * vnoise(p, 60, 11)); S += .00068 * g; M['vein'] = np.maximum(M['vein'], g)
    # ulnar styloid, thumb muscle, palm lines, wrist creases
    S += .0030 * np.exp(-((p[:, 0] + .021) / .008) ** 2 - ((p[:, 2] - .020) / .010) ** 2) * dors
    lines = [[(.036, -.062), (.022, -.052), (.012, -.034), (.008, -.012), (.010, .0)], [(.036, -.063), (.016, -.060), (-.008, -.050), (-.026, -.036)], [(-.034, -.066), (-.018, -.070), (.004, -.077), (.013, -.088)], [(.0, -.012), (.0, -.04), (-.004, -.070)]]
    for li, l in enumerate(lines):
        l = smooth(l)
        ds, t2 = polyd(p * [1, 0, 1], [np.array([x + .0008 * np.sin(z * 400), 0, z]) for x, z in l]); ds = ds + (vnoise(p, 300, 12) - .5) * .0008; w = gauss(ds, .00055) * palm * (who >= 0) * (.45 if li == 3 else 1); H -= .00034 * w; M['crease'] += w * .8; S -= .0006 * gauss(ds, .003) * palm
    for o, a in ((.006, 1), (.0115, .7), (.018, .35)): w = gauss(p[:, 2] - o - .0016 * np.cos(p[:, 0] * 90) - (vnoise(p, 250, 13) - .5) * .002, .0005) * palm; H -= .00028 * a * w; M['crease'] += .7 * a * w
    for x0 in (-.002, .005): S += .0011 * gauss(p[:, 0] - x0, .0017) * palm * ss(-.004, .012, p[:, 2]) * ss(.09, .03, p[:, 2])
    return S, H, M, dors, palm, who
S, _, _, _, _, _ = anatomy(V, N); V = V + N * S[:, None]; N = normals(V, F); print('verts', len(V), 'faces', len(F), 'sculpt mm', S.min() * 1e3, S.max() * 1e3)

# ---- bake maps ---------------------------------------------------------------------------------------
pm = np.zeros((TS, TS, 3), 'f4'); nm = np.zeros((TS, TS, 3), 'f4'); cov = np.zeros((TS, TS), bool)
for t in range(len(F)):
    q = UF[t] * TS - .5; lo = np.maximum(np.floor(q.min(0)).astype(int), 0); hi = np.minimum(np.ceil(q.max(0)).astype(int) + 1, TS); X, Y = np.meshgrid(np.arange(lo[0], hi[0]), np.arange(lo[1], hi[1])); (x0, y0), (x1, y1), (x2, y2) = q; D = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
    if abs(D) < 1e-9: continue
    a = ((y1 - y2) * (X - x2) + (x2 - x1) * (Y - y2)) / D; b2 = ((y2 - y0) * (X - x2) + (x0 - x2) * (Y - y2)) / D; c = 1 - a - b2; m = (a >= -.02) & (b2 >= -.02) & (c >= -.02); yy, xx = Y[m], X[m]; w = np.stack([a[m], b2[m], c[m]], 1); pm[yy, xx] = w @ V[F[t]]; nm[yy, xx] = w @ N[F[t]]; cov[yy, xx] = True
idx = nd.distance_transform_edt(~cov, return_distances=False, return_indices=True); near = nd.binary_dilation(cov, iterations=10); pm = pm[idx[0], idx[1]]; nm = nm[idx[0], idx[1]]; nm /= np.linalg.norm(nm, axis=2)[..., None] + 1e-9
p, nn = pm[near].astype(float), nm[near].astype(float); _, H, M, dors, palm, who = anatomy(p, nn); M = {k: np.clip(v, 0, 1) for k, v in M.items()}
arm = ss(.0, .05, p[:, 2]); skin = 1 - M['nail']
# micro relief: polygonal skin cells (F2-F1 Worley), stretched across the back of the hand, plus friction ridges on the pads
def cells(q, sd): # approximate Worley with jittered grid
    i = np.floor(q).astype(int); R = np.random.RandomState(sd).rand(32, 32, 32, 3); d1 = np.full(len(q), 9.); d2 = d1.copy()
    for a in (-1, 0, 1):
        for b3 in (-1, 0, 1):
            for c in (-1, 0, 1):
                o = i + [a, b3, c]; r = R[o[:, 0] % 32, o[:, 1] % 32, o[:, 2] % 32]; ds = np.linalg.norm(o + r - q, axis=1); d2 = np.where(ds < d1, d1, np.minimum(d2, ds)); d1 = np.minimum(d1, ds)
    return d2 - d1
c1 = cells(p * [820, 820, 640], 1); c2 = cells(p * [1700, 1700, 1400], 2); rough_skin = .7 + .6 * vnoise(p, 90, 21)
H += skin * (1 - .75 * palm) * rough_skin * (-.000050 * ss(.22, 0, c1) - .000024 * ss(.25, 0, c2)) + skin * palm * -.000020 * ss(.25, 0, c2)
rid = np.sin((p[:, 2] + .35 * p[:, 0] + .0022 * vnoise(p, 170, 23)) * 2 * np.pi / .00058); H += .000014 * rid * palm * skin * ss(.0, .3, M['pad'] + M['tip']); H += skin * .00010 * (vnoise(p, 260, 24) - .5)
pore = ss(.80, .93, vnoise(p, 1500, 25)) * dors * skin; H -= .00005 * pore
# albedo (sRGB): weathered outdoor skin, redder over joints and tips, cooler over veins, paler palm
lin = lambda c: np.array(c) / 255.; C = np.tile(lin([190, 137, 108]), (len(p), 1)); mix = lambda C, c, k: C + (lin(c) - C) * np.clip(k, 0, 1)[:, None]
C = mix(C, [206, 154, 131], palm * .85); C = mix(C, [176, 122, 92], dors * .35 + arm * dors * .25)
m1, m2, m3 = vnoise(p, 45, 31), vnoise(p, 130, 32), vnoise(p, 420, 33); C = mix(C, [196, 118, 96], ss(.45, .85, m1) * .30); C = mix(C, [214, 168, 138], ss(.55, .9, m2) * .28); C = mix(C, [158, 100, 76], ss(.55, .9, m3) * .20)
C = mix(C, [186, 98, 82], M['knuckle'] * dors * .50); C = mix(C, [204, 116, 101], M['tip'] * .42); C = mix(C, [205, 122, 106], M['pad'] * palm * .30); C = mix(C, [140, 122, 112], M['vein'] * .42); C = mix(C, [128, 70, 52], np.clip(M['crease'], 0, 1) * (.50 - .24 * palm))
sun = ss(.82, .90, vnoise(p, 210, 34)) * ss(.4, .7, vnoise(p, 40, 35)) * dors; C = mix(C, [126, 76, 50], sun * .28)
C *= (1 - .10 * ss(.2, 0, c1) * (1 - palm * .7))[:, None]; C = mix(C, [96, 62, 44], pore * .22)
C = mix(C, [203, 142, 124], M['fold'] * .4); nail = lin([203, 143, 122]) * (1 + .05 * (vnoise(p * [3, 3, .25], 700, 36) - .5))[:, None]; C = C + (nail - C) * (M['nail'] * .95)[:, None]; C = mix(C, [219, 178, 160], M['lunula'] * .5); C = mix(C, [206, 184, 154], M['free'] * .75); C = mix(C, [92, 56, 42], M['groove'] * .55 * ss(.2, .7, vnoise(p, 300, 37) + .25))
C = mix(C, [84, 62, 46], np.clip(M['crease'], 0, 1) * palm * .10 + ss(.62, .85, vnoise(p, 75, 38)) * .10)      # a little honest dirt
# fine arm hair: short strokes painted along the arm
him = Image.new('L', (TS, TS)); from PIL import ImageDraw
dr = ImageDraw.Draw(him); r2 = np.random.RandomState(5); x0, x1 = .792 * TS, .992 * TS
for _ in range(2300):
    x, y = r2.uniform(x0, x1), r2.uniform(.05, .98) * TS; q = nm[int(y), int(min(x, TS - 1))]
    if q[1] < r2.uniform(-.1, .8): continue
    ln = r2.uniform(35, 85); a = r2.normal(0, .38); pts = [(x + np.sin(a + .35 * s_) * ln * s_ * .55, y - np.cos(a) * ln * s_) for s_ in np.linspace(0, 1, 6)]; dr.line(pts, fill=int(r2.uniform(60, 150) * min(1, max(0, (y / TS - .03) * 5))), width=1)
hair = nd.gaussian_filter(np.asarray(him, float) / 255, .6)[near]; C = mix(C, [70, 46, 32], hair * .5); H += .00006 * hair
hm = np.zeros((TS, TS)); hm[near] = H; hm = hm[idx[0], idx[1]] if False else hm
gu = np.linalg.norm(np.gradient(pm, axis=1), axis=2) + 1e-7; gv = np.linalg.norm(np.gradient(pm, axis=0), axis=2) + 1e-7; med = np.median(gu[cov]); gu = np.clip(nd.median_filter(gu, 5), med * .3, med * 4); gv = np.clip(nd.median_filter(gv, 5), med * .3, med * 4); hs = nd.gaussian_filter(hm, .55)
nx, ny = -np.gradient(hs, axis=1) / gu, -np.gradient(hs, axis=0) / gv; inner = nd.binary_erosion(near, iterations=2); nx[~inner] = 0; ny[~inner] = 0; g = 1.15; nz = 1 / np.sqrt(1 + (nx * g) ** 2 + (ny * g) ** 2); Nrm = np.stack([nx * g * nz, ny * g * nz, nz], 2) * .5 + .5
cav = np.clip(.5 + (hs - nd.gaussian_filter(hs, 7)) / .00028, 0, 1); ao = np.clip(.62 + .76 * cav, 0, 1); web = np.zeros((TS, TS)); 
tr = cKDTree(V); 
sub = p[::9]; dsub, _ = cKDTree(V).query(sub + nn[::9] * .0085); occ = np.interp(dsub, [.0025, .0082], [.45, 1]); aoB = np.ones((TS, TS)); ys, xs = np.nonzero(near); aoB[ys[::9], xs[::9]] = occ; w = np.zeros((TS, TS)); w[ys[::9], xs[::9]] = 1; aoB = nd.gaussian_filter(aoB * w, 4) / (nd.gaussian_filter(w, 4) + 1e-6); ao = ao * np.where(near, aoB, 1)
full = lambda v, dflt: (lambda a: (a.__setitem__(near, v), a[idx[0], idx[1]])[1] if False else a)(np.full((TS, TS), dflt, float))
ro = np.full((TS, TS), .55); ro[near] = np.clip(.53 + .10 * (vnoise(p, 160, 41) - .5) - .05 * dors + .05 * palm - .05 * M['knuckle'] - .26 * M['nail'] + .16 * M['free'] + .10 * np.clip(M['crease'], 0, 1), .22, .8)
thin = np.zeros((TS, TS)); fing = np.zeros(len(p)); 
for f in FINGERS:
    for k, k2 in zip(CH[f][1:-1], CH[f][2:]): fing = np.maximum(fing, gauss(seg(p, BT[k], BT[k2])[0], .013))
thin[near] = np.clip(.18 + .75 * fing + .1 * M['tip'] - .3 * arm, 0, 1)
alb = np.zeros((TS, TS, 3)); alb[near] = np.clip(C, 0, 1); far = ~near; di = nd.distance_transform_edt(far, return_distances=False, return_indices=True); alb = alb[di[0], di[1]]
sv = lambda a, nme, q, s=None: (lambda im: (im.resize((s, s), Image.LANCZOS) if s else im).save(f'{OUT}/{nme}.webp', quality=q, method=6))(Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('u1')))
sv(alb, 'skin_albedo', 84); sv(Nrm, 'skin_normal', 84); sv(np.stack([ao, ro, thin], 2), 'skin_orm', 80, 1024)

# ---- export: split at UV seams, 4 weights, quantised ----------------------------------------------------
key = np.concatenate([F.reshape(-1, 1), np.round(UF.reshape(-1, 2) * 65535)], 1).astype(int); uq, fi, ix = np.unique(key, axis=0, return_index=True, return_inverse=True); ix = ix.ravel(); vi = uq[:, 0]; w = Wt[vi]; o = np.argsort(-w, 1)[:, :4]; ww = np.take_along_axis(w, o, 1); ww /= ww.sum(1)[:, None]; w8 = np.floor(ww * 255 + .5).astype(int); w8[:, 0] += 255 - w8.sum(1)
lo, hi = V.min(0), V.max(0); q = np.round((V[vi] - lo) / (hi - lo) * 65535).astype('<u2'); assert len(uq) < 65536
blob = b''.join([q.tobytes(), uq[:, 1:].astype('<u2').tobytes(), np.round(N[vi] * 127).astype('i1').tobytes(), o.astype('u1').tobytes(), w8.astype('u1').tobytes(), ix.astype('<u2').tobytes()]); open(f'{OUT}/hand.bin', 'wb').write(blob)
def mq(R): # matrix to quaternion
    t = np.trace(R); 
    if t > 0: s_ = np.sqrt(t + 1) * 2; return [(R[2, 1] - R[1, 2]) / s_, (R[0, 2] - R[2, 0]) / s_, (R[1, 0] - R[0, 1]) / s_, s_ / 4]
    i = int(np.argmax(np.diag(R))); a, c = (i + 1) % 3, (i + 2) % 3; s_ = np.sqrt(1 + R[i, i] - R[a, a] - R[c, c]) * 2; r = [0, 0, 0, 0]; r[i] = s_ / 4; r[a] = (R[a, i] + R[i, a]) / s_; r[c] = (R[c, i] + R[i, c]) / s_; r[3] = (R[c, a] - R[a, c]) / s_; return r
par = [-1] * NB
for f in FINGERS:
    pv = 24
    for k in CH[f]: par[k] = pv; pv = k
par[24] = FB; par[FB] = FA; BR += [np.eye(3)] * 2; BT += [np.array([0, 0, .0]), np.array([0, 0, .26])]
rad = {f: [float(np.percentile(np.linalg.norm(frame(k, V[who_ == fi])[:, :2], axis=1)[np.abs(frame(k, V[who_ == fi])[:, 2] + ray_len(k, k2) * .5) < .004], 50)) for k, k2 in zip(CH[f][1:-1], CH[f][2:])] for fi, f in enumerate(FINGERS) for who_ in [np.stack([np.min([seg(V, BT[CH[g][i]], BT[CH[g][i + 1]])[0] for i in range(1, len(CH[g]) - 1)], 0) for g in FINGERS]).argmin(0)]}
json.dump(dict(nv=len(uq), ni=len(ix), lo=lo.round(6).tolist(), hi=hi.round(6).tolist(), names=names + ['foreB', 'foreA'], parent=par, pos=[np.round(t, 5).tolist() for t in BT], quat=[np.round(mq(r), 5).tolist() for r in BR], chain=CH, radius=rad), open(f'{OUT}/hand.json', 'w')); print('export', len(uq), len(ix) // 3, len(blob), rad)
