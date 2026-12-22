"""Turns the Poly Haven (CC0) source maps into the small webp files embedded in the game.
Usage: python3 build_textures.py source_dir out_dir"""
import sys, numpy as np
from PIL import Image
SRC, OUT = sys.argv[1], sys.argv[2]
im = lambda f, s: np.asarray(Image.open(f'{SRC}/{f}').convert('RGB').resize((s, s), Image.LANCZOS), 'f4') / 255
def save(a, name, q): Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype('u1')).save(f'{OUT}/{name}.webp', quality=q, method=6)

def hdr(f):   # Radiance RGBE reader
    d = open(f, 'rb').read(); h = d.index(b'\n\n') + 2; e = d.index(b'\n', h); t = d[h:e].split(); H, W = int(t[1]), int(t[3]); o = e + 1; out = np.zeros((H, W, 4), 'u1')
    for y in range(H):
        o += 4
        for c in range(4):
            x = 0
            while x < W:
                k = d[o]
                if k > 128: out[y, x:x + k - 128, c] = d[o + 1]; x += k - 128; o += 2
                else: out[y, x:x + k, c] = np.frombuffer(d, 'u1', k, o + 1); x += k; o += k + 1
    return out[..., :3] * np.exp2(out[..., 3:].astype('f4') - 136)

# colour + normal.xy packed: rgb webp for colour, and a second webp holding normal x, normal y, roughness
for name, size, qc, qn, ns in [('leafy_grass', 1024, 62, 60, 512), ('farm_soil', 512, 70, 62, 512), ('wood_planks_grey', 512, 74, 66, 512), ('stacked_stone_wall', 512, 74, 66, 512), ('rusty_painted_metal', 512, 72, 60, 256),
                               ('denim_fabric', 512, 78, 72, 512), ('brown_leather', 512, 88, 86, 512), ('rust_coarse_01', 512, 80, 80, 256)]:
    save(im(f'{name}_diff.jpg', size), name, qc); n = im(f'{name}_nor_gl.jpg', ns); r = im(f'{name}_rough.jpg', ns); save(np.dstack([n[..., 0], n[..., 1], r[..., 0]]), name + '_n', qn)
def bark(s, z): return np.asarray(Image.open(f'{SRC}/tree_small_02/textures/tree_small_02_{s}_1k.jpg').convert('RGB').resize((z, z), Image.LANCZOS), 'f4') / 255
save(bark('diff', 512), 'bark', 72); save(np.dstack([bark('nor_gl', 512)[..., :2], bark('arm', 512)[..., 1]]), 'bark_n', 66)

# flannel: the scanned weave (luminance and normals) recoloured into a red and navy work-shirt check
w = im('fabric_pattern_05_diff.jpg', 1024)[60:300, 60:300].mean(2); w = np.asarray(Image.fromarray(w).resize((512, 512), Image.LANCZOS)); w = w / w.mean(); u = np.arange(512) / 512
def stripes(t): k = np.zeros(len(t)); lo = np.zeros(len(t)); k[(t % .5) < .25] = 1; f = t % .5; lo[(abs(f - .125) < .012) | (abs(f - .375) < .012)] = 1; return k, lo
k, lo = stripes(u); red, navy, cream = (np.array(c) / 255. for c in ([134, 30, 24], [27, 33, 50], [206, 186, 150])); thread = ((np.add.outer(np.arange(512), np.arange(512)) // 2) % 2)[..., None]
V_ = np.where(k[None, :, None] > 0, red, navy) * np.ones((512, 1, 1)); H_ = np.where(k[:, None, None] > 0, red, navy) * np.ones((1, 512, 1)); V_ = np.where(lo[None, :, None] > 0, cream, V_); H_ = np.where(lo[:, None, None] > 0, cream, H_)
mixd = np.where(thread, V_, H_) * .5 + (V_ + H_) * .25; save(mixd * np.clip(w, .5, 1.5)[..., None] ** 1.2, 'flannel', 82); n = im('fabric_pattern_05_nor_gl.jpg', 1024)[60:300, 60:300]; n = np.asarray(Image.fromarray((n * 255).astype('u1')).resize((512, 512), Image.LANCZOS), 'f4') / 255; r = np.full((512, 512), .93); save(np.dstack([n[..., 0], n[..., 1], r]), 'flannel_n', 76)

# photographed grass tufts, repacked with their bases on one line
d = np.asarray(Image.open(f'{SRC}/grass_medium_01_diff_1k.jpg').convert('RGB')); al = np.asarray(Image.open(f'{SRC}/grass_medium_01_alpha_1k.png').convert('L')); at = np.zeros((256, 1024, 4), 'u1')
for i, (x0, y0, x1, y1) in enumerate([(205, 762, 485, 902), (585, 768, 785, 878), (25, 880, 185, 996), (580, 880, 780, 1018)]):
    c = np.dstack([d, al])[y0:y1, x0:x1]; k = min(250 / c.shape[1], 250 / c.shape[0]); t = np.asarray(Image.fromarray(c).resize((int(c.shape[1] * k), int(c.shape[0] * k)), Image.LANCZOS)); o = i * 256 + (256 - t.shape[1]) // 2; at[256 - t.shape[0]:, o:o + t.shape[1]] = t
from scipy import ndimage as nd
m = at[..., 3] > 100; ix = nd.distance_transform_edt(~m, return_distances=False, return_indices=True); at[..., :3] = at[..., :3][ix[0], ix[1]]; Image.fromarray(at).save(f'{OUT}/tufts.webp', quality=76, method=6); print('tuft mean', at[m][:, :3].mean(0))

# sky: upper half of the panorama, stored as sqrt(radiance / 4); the sun disc is clamped and handled by the directional light
s = hdr(f'{SRC}/evening4.hdr'); H, W = s.shape[:2]; L = s @ np.array([.2126, .7152, .0722], 'f4'); y, x = np.unravel_index(L.argmax(), L.shape); el = 90 - (y + .5) / H * 180; az = (x + .5) / W * 360
m = L > np.percentile(L, 99.99); print('sun elevation', round(el, 2), 'azimuth', round(az, 2), 'max', L.max(), 'median', np.median(L[:H // 2]), 'horizon', s[H // 2 - 12:H // 2 - 2].mean((0, 1)), 'zenith', s[:200].mean((0, 1)))
up = np.roll(s[:H // 2], W // 2 - x, axis=1)      # sun now sits at u = .5
g = np.median(L[:H // 2]); up = up / g * .42; up = np.asarray(np.stack([np.asarray(Image.fromarray(up[..., c]).resize((2048, 512), Image.BOX)) for c in range(3)], 2)); save(np.sqrt(np.clip(up / 4, 0, 1)), 'sky', 82)
h = up[-10:-2].mean(0); print('horizon at sun', h[1000:1048].mean(0), 'away', np.vstack([h[:24], h[-24:]]).mean(0), 'side', h[500:548].mean(0), 'mean sky', up.mean((0, 1)))
