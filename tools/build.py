"""Packs src/index.src.html and assets/ into the single playable index.html. Usage: python3 tools/build.py"""
import base64, json, pathlib
root = pathlib.Path(__file__).resolve().parent.parent; A = {}
for f in sorted((root / 'assets').iterdir()):
    if f.suffix in ('.webp', '.bin'): A[f.name] = base64.b64encode(f.read_bytes()).decode()
    elif f.suffix == '.json': A[f.name] = f.read_text()
src = (root / 'src/index.src.html').read_text(); assert src.count('/*ASSETS*/') == 1
out = src.replace('/*ASSETS*/', 'const ASSETS = {\n' + ',\n'.join(f'{json.dumps(k)}:{json.dumps(v)}' for k, v in A.items()) + '\n};')
(root / 'index.html').write_text(out); print(f'index.html {len(out) / 1e6:.2f} MB, {len(A)} assets')
