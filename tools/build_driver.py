"""Makes the full-body driver used by the third-person view: assets/driver.{bin,json} and driver_*.webp.
Sources (all CC0, see CREDITS.md): the MakeHuman base mesh, targets, rig and weights shipped with MPFB, plus MakeHuman asset packs.
Usage: python3 -I tools/build_driver.py <mpfb/data> <system assets> <hats01 pack> <shoes01 pack> <repo root>"""
import sys, json, gzip, re, pathlib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
DATA, SYS, HATS, SHOES, ROOT = map(pathlib.Path, sys.argv[1:6]); OUT = ROOT / 'assets'

def obj(path):
    v, t, f, g, cur = [], [], [], [], ''
    for l in open(path, errors='replace'):
        p = l.split()
        if not p: continue
        if p[0] == 'v': v.append([float(x) for x in p[1:4]])
        elif p[0] == 'vt': t.append([float(x) for x in p[1:3]])
        elif p[0] == 'g': cur = p[1] if len(p) > 1 else ''
        elif p[0] == 'f':
            c = [(q.split('/') + ['', ''])[:2] for q in p[1:]]; f.append([(int(a) - 1, int(b) - 1 if b else 0) for a, b in c]); g.append(cur)
    return np.array(v), np.array(t if t else [[0, 0]]), f, g

B, BT, BF, BG = obj(DATA / '3dobjs/base.obj')
def target(name, w):
    for l in gzip.open(DATA / 'targets/macrodetails' / (name + '.target.gz'), 'rt'):
        if l[0] != '#' and l.strip(): i, x, y, z = l.split(); B[int(i)] += w * np.array([float(x), float(y), float(z)])
for age, wa in (('young', .6), ('old', .4)): # a fit man of about fifty
    target(f'caucasian-male-{age}', wa)
    for mus, wm in (('averagemuscle', .7), ('maxmuscle', .3)):
        for wei, ww in (('averageweight', .82), ('maxweight', .18)): target(f'universal-male-{age}-{mus}-{wei}', wa * wm * ww)

# skeleton: only the bones the game drives
rig = json.load(open(DATA / 'rigs/standard/rig.game_engine.json')); W = json.load(open(DATA / 'rigs/standard/weights.game_engine.json'))['weights']
groups = {}
for f, g in zip(BF, BG): groups.setdefault(g, set()).update(a for a, _ in f)
at = lambda s: B[sorted(groups[s['cube_name']])].mean(0) if s['strategy'] == 'CUBE' else B[s['vertex_indices']].mean(0) if s['strategy'] == 'MEAN' else B[s['vertex_index']]
BONES = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head'] + [b + s for s in ('_l', '_r') for b in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot')]
PARENT = [-1 if b == 'pelvis' else BONES.index(rig[b]['parent']) for b in BONES]; HEAD = np.array([at(rig[b]['head']) for b in BONES]); TAIL = np.array([at(rig[b]['tail']) for b in BONES])
def owner(n):
    while n not in BONES: n = rig[n]['parent']
    return BONES.index(n)
BW = np.zeros((len(B), len(BONES)))
for n, l in W.items():
    if n == 'Root': continue
    for i, w in l: BW[int(i), owner(n)] += w
BW /= np.maximum(BW.sum(1, keepdims=True), 1e-9)

def mhclo(path):
    lines = open(path, errors='replace').read().splitlines(); sc, vs, dele, mode = [1, 1, 1], [], set(), ''
    name = None
    for l in lines:
        p = l.split()
        if not p or p[0][0] == '#': continue
        if p[0] in ('x_scale', 'y_scale', 'z_scale'): k = 'xyz'.index(p[0][0]); sc[k] = abs(B[int(p[1])][k] - B[int(p[2])][k]) / float(p[3]); continue
        if p[0] == 'obj_file': name = p[1]; continue
        if p[0] in ('verts', 'weights', 'delete_verts'): mode = p[0]; continue
        if re.match(r'^[a-zA-Z_]', p[0]): mode = ''; continue
        if mode == 'verts': vs.append(([int(p[0])] * 3, [1, 0, 0], [0, 0, 0]) if len(p) < 6 else ([int(x) for x in p[:3]], [float(x) for x in p[3:6]], [float(x) for x in p[6:9]]))
        elif mode == 'delete_verts':
            q = [int(x) if x != '-' else x for x in p]; i = 0
            while i < len(q):
                if i + 2 < len(q) and q[i + 1] == '-': dele.update(range(q[i], q[i + 2] + 1)); i += 3
                else: dele.add(q[i]); i += 1
    I, w, o = (np.array([v[k] for v in vs]) for k in range(3)); _, t, f, _ = obj(path.parent / name)
    return (B[I] * w[..., None]).sum(1) + o * np.array(sc), t, f, (BW[I] * np.clip(w, 0, None)[..., None]).sum(1), dele

suit = mhclo(SYS / 'clothes/male_casualsuit03/male_casualsuit03.mhclo'); boots = mhclo(next(SHOES.rglob('toigo_ankle_boots_male.mhclo'))); hat = mhclo(SYS / 'clothes/fedora01/fedora.mhclo' if (SYS / 'clothes/fedora01/fedora.mhclo').exists() else next((SYS / 'clothes/fedora01').glob('*.mhclo')))
hair = mhclo(next((SYS / 'hair/short02').glob('*.mhclo'))); eyes = mhclo(SYS / 'eyes/low-poly/low-poly.mhclo'); brow = mhclo(next((SYS / 'eyebrows/eyebrow001').glob('*.mhclo')))

tall = np.ptp(B[sorted(groups['body'])][:, 1]); SC = 1.80 / tall # 1.80 m
upper = np.linalg.norm(HEAD[BONES.index('lowerarm_l')] - HEAD[BONES.index('upperarm_l')]) * SC
flip = np.array([-1, 1, -1]) * SC # face the tractor's -Z
fore = np.linalg.norm(HEAD[BONES.index('hand_l')] - HEAD[BONES.index('lowerarm_l')]) * SC; print('scale', SC, 'arm', upper, fore)

def pack(P, T, F, w, cuff=False, tuck=0):
    """Splits vertices at texture seams, shares normals across them, and keeps the four strongest bones."""
    P = P * flip; w = w.copy()
    if cuff: # let the end of the sleeve turn with the wrist
        for s in ('_l', '_r'):
            a, b, h = (BONES.index(n + s) for n in ('upperarm', 'lowerarm', 'hand')); p, q = HEAD[b] * flip, HEAD[h] * flip; t = np.clip(((P - p) @ (q - p)) / ((q - p) @ (q - p)), 0, 1); k = np.clip((t - .25) / .7, 0, 1); k = k * k * (3 - 2 * k); m = w[:, b] + w[:, h]; w[:, h] = m * k; w[:, b] = m * (1 - k)
    tri = [];
    for f in F:
        for i in range(1, len(f) - 1): tri.append((f[0], f[i], f[i + 1]))
    V = np.array([[c[0] for c in t] for t in tri]); n = np.zeros_like(P); fn = np.cross(P[V[:, 1]] - P[V[:, 0]], P[V[:, 2]] - P[V[:, 0]])
    for k in range(3): np.add.at(n, V[:, k], fn)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12); ids, idx = {}, []
    for t in tri:
        for c in t: idx.append(ids.setdefault(c, len(ids)))
    vi = np.array([c[0] for c in ids]); ti = np.array([c[1] for c in ids]); ww = w[vi]; o = np.argsort(-ww, 1)[:, :4]; v4 = np.take_along_axis(ww, o, 1); v4 /= np.maximum(v4.sum(1, keepdims=True), 1e-9); q = np.round(v4 * 255).astype(int); q[:, 0] += 255 - q.sum(1)
    return dict(p=P[vi], n=n[vi], t=T[ti], j=o, w=q, i=np.array(idx))

hidden = suit[4] | boots[4]; headB, neckB = BONES.index('head'), BONES.index('neck_01'); body = groups['body']
faceF = [f for f, g in zip(BF, BG) if g == 'body' and all(BW[a, headB] + BW[a, neckB] + BW[a, BONES.index('spine_03')] * .999 > .6 and a not in suit[4] for a, _ in f)]
topY = B[[a for a in body], 1].max(); ymin = HEAD[neckB][1] - .55; faceF = [f for f in faceF if min(B[a, 1] for a, _ in f) > ymin]

# ---- textures ----
def png(p): return Image.open(p)
def save(im, name, q): im.save(OUT / name, 'WEBP', quality=q, method=6)
d = SYS / 'clothes/male_casualsuit03'; N = 1024
src = np.asarray(png(d / 'male_casualsuit03_diffuse.png').convert('RGB').resize((N, N), Image.LANCZOS)).astype(float) / 255; ao = np.asarray(png(d / 'male_casualsuit03_ao.png').convert('L').resize((N, N), Image.LANCZOS)).astype(float) / 255
shirt = Image.new('L', (N, N), 0); used = Image.new('L', (N, N), 0); ds, du = ImageDraw.Draw(shirt), ImageDraw.Draw(used)
seen = {}
par = list(range(len(suit[0])))
def find(a):
    while par[a] != a: par[a] = par[par[a]]; a = par[a]
    return a
for f in suit[2]:
    for a, _ in f[1:]: par[find(a)] = find(f[0][0])
for f in suit[2]:
    xy = [(suit[1][t][0] * N, (1 - suit[1][t][1]) * N) for _, t in f]; c = np.mean(xy, 0).astype(int) % N; seen.setdefault(find(f[0][0]), []).append(src[c[1], c[0]])
blue = {k: np.mean(v, 0)[2] > np.mean(v, 0)[0] + .03 for k, v in seen.items()}; print('garment parts', {k: (len(v), bool(blue[k])) for k, v in seen.items()})
for f in suit[2]:
    xy = [(suit[1][t][0] * N, (1 - suit[1][t][1]) * N) for _, t in f]; du.polygon(xy, fill=255, outline=255)
    c = np.mean(xy, 0).astype(int) % N
    if not blue[find(f[0][0])]: ds.polygon(xy, fill=255, outline=255)
shirtM = np.asarray(shirt.filter(ImageFilter.MaxFilter(9))).astype(float)[..., None] / 255
# texel size on the body, so the check has the same size as on the first-person sleeve (15 cm per repeat)
k3 = k2 = 0
for f in suit[2]:
    if not blue[find(f[0][0])]: a, b = f[0], f[1]; k3 += np.linalg.norm(suit[0][a[0]] - suit[0][b[0]]) * SC; k2 += np.linalg.norm(suit[1][a[1]] - suit[1][b[1]]) * N
rep = .15 / (k3 / k2); fl = png(OUT / 'flannel.webp').convert('RGB'); s = max(8, round(rep)); fl = np.asarray(fl.resize((s, s), Image.LANCZOS)).astype(float) / 255; yy, xx = np.mgrid[0:N, 0:N]; plaid = fl[yy % s, xx % s]; print('plaid repeat px', s)
jean = src * np.array([.80, .84, .90]); col = np.where(shirtM > .5, plaid * (.55 + .45 * ao[..., None]), jean * (.6 + .4 * ao[..., None]))
def bleed(col, mask, n=10): # carry colour past the island edges so mip levels stay clean
    c, m = col.copy(), mask.copy()
    for _ in range(n):
        s = np.zeros_like(c); k = np.zeros(m.shape)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)): r = np.roll(m, (dy, dx), (0, 1)); s += np.roll(c, (dy, dx), (0, 1)) * r[..., None]; k += r
        g = (m == 0) & (k > 0); c[g] = s[g] / k[g][:, None]; m[g] = 1
    return c, m
um = (np.asarray(used) > 0).astype(float); col, m2 = bleed(col, um, 12); col[m2 == 0] = col[um > 0].mean(0)
im8 = lambda a: Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('uint8')); save(im8(col), 'driver_suit.webp', 82)
save(png(d / 'male_casualsuit03_normal.png').convert('RGB').resize((N, N), Image.LANCZOS), 'driver_suit_n.webp', 84)
# face: crop the part of the skin sheet that is used
sk = png(SYS / 'skins/middleage_caucasian_male/middleage_lightskinned_male_diffuse.png').convert('RGB'); w, h = sk.size; atlas = Image.new('RGB', (1024, 1024)); BT2 = np.zeros((len(BT), 2))
inHead = [all(BT[t][0] > .62 and .15 < BT[t][1] < .9 for _, t in f) for f in faceF]
for part, (x0, y0, x1, y1) in ((True, (0, 0, 800, 1024)), (False, (804, 0, 1024, 512))): # the head, then the bit of chest and nape inside the collar
    fs = [f for f, q in zip(faceF, inHead) if q == part]; uv = np.array([BT[t] for f in fs for _, t in f]); lo, hi = np.clip(uv.min(0) - .004, 0, 1), np.clip(uv.max(0) + .004, 0, 1); print('skin part', part, len(fs), lo, hi)
    atlas.paste(sk.crop((int(lo[0] * w), int((1 - hi[1]) * h), int(hi[0] * w), int((1 - lo[1]) * h))).resize((x1 - x0, y1 - y0), Image.LANCZOS), (x0, y0))
    for t in {t for f in fs for _, t in f}: q = (BT[t] - lo) / (hi - lo); BT2[t] = [(x0 + q[0] * (x1 - x0)) / 1024, 1 - (y0 + (1 - q[1]) * (y1 - y0)) / 1024]
save(atlas, 'driver_face.webp', 88)
# straw hat: weave from the fedora sheet, recoloured
hd = png(next((SYS / 'clothes/fedora01').glob('*diffuse*'))).convert('RGB').resize((512, 512), Image.LANCZOS); g = np.asarray(hd.convert('L')).astype(float) / 255; g = g / g.mean(); yy, xx = np.mgrid[0:512, 0:512]; weave = .90 + .10 * np.sin(xx * 1.05) * np.sin(yy * 1.05); straw = np.stack([np.clip(.45 + .55 * g, .4, 1.25) * weave * c for c in (.80, .66, .43)], -1); save(im8(straw), 'driver_hat.webp', 84)
save(png(next((SYS / 'clothes/fedora01').glob('*normal*'))).convert('RGB').resize((512, 512), Image.LANCZOS), 'driver_hat_n.webp', 82)
save(png(next((SYS / 'hair/short02').glob('*diffuse*'))).convert('RGBA').resize((512, 512), Image.LANCZOS), 'driver_hair.webp', 84)
bt = np.asarray(png(next(SHOES.rglob('BootsAnkleM.png'))).convert('RGB').resize((512, 512), Image.LANCZOS)).astype(float) / 255; le = np.asarray(png(OUT / 'brown_leather.webp').convert('RGB').resize((256, 256))).astype(float) / 255; le = np.tile(le.mean(-1) / le.mean(), (2, 2))[..., None]; save(im8(np.clip(bt * 1.7 * (.55 + .45 * le), 0, 1)), 'driver_boot.webp', 80)
save(png(SYS / 'eyes/materials/brown_eye.png').convert('RGB').resize((128, 128), Image.LANCZOS), 'driver_eye.webp', 85)
save(png(next((SYS / 'eyebrows/eyebrow001').glob('*.png'))).convert('RGBA').resize((256, 256), Image.LANCZOS), 'driver_brow.webp', 85)

# hair under the hat: drop what would poke through the crown
M = dict(suit=pack(*suit[:4], cuff=True), boot=pack(*boots[:4]), face=pack(B, BT2, faceF, BW), hat=pack(*hat[:4]), hair=pack(*hair[:4]), eye=pack(*eyes[:4]), brow=pack(*brow[:4]))
blob, meta = b'', dict(bones=BONES, parent=PARENT, head=(HEAD * flip).round(5).tolist(), tail=(TAIL * flip).round(5).tolist(), parts={})
mouth = B[[a for a in groups['body'] if BW[a, headB] > .9 and abs(B[a, 0]) < .02]]; meta['arm'] = [round(float(upper), 5), round(float(fore), 5)]
for k, m in M.items():
    lo, hi = m['p'].min(0), m['p'].max(0); e = dict(n=len(m['p']), i=len(m['i']), lo=lo.round(6).tolist(), size=(hi - lo).round(6).tolist(), at=len(blob)); assert e['n'] < 65536
    chunks = [np.round((m['p'] - lo) / (hi - lo) * 65535).astype('<u2'), np.round(m['t'] * 16384).astype('<i2'), np.round(m['n'] * 127).astype('i1'), m['j'].astype('u1'), m['w'].astype('u1'), m['i'].astype('<u2')]
    for c in chunks: b = c.tobytes(); blob += b + b'\0' * (-len(b) % 4)
    meta['parts'][k] = e; print(k, e['n'], 'vertices', e['i'] // 3, 'triangles')
(OUT / 'driver.bin').write_bytes(blob); (OUT / 'driver.json').write_text(json.dumps(meta, separators=(',', ':'))); print('driver.bin', len(blob))
