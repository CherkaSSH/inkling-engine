#!/usr/bin/env python3
"""Compare two tensor dumps (tools/ref_dump.cpp vs inkling qwen4exp --dump): max |diff| per name.

usage: cmp_dump.py REF_DIR OURS_DIR [name-regex]
When the reference holds fewer tokens (llama.cpp crops the last layer to the output row), the last rows
of ours are compared.
"""
import re, struct, sys
from pathlib import Path


def index(d):
    out = {}
    for line in (Path(d) / 'index.txt').read_text().splitlines():
        f = line.rsplit(' ', 4)
        out[f[0]] = [int(x) for x in f[1:]]
    return out


def load(d, name):
    b = (Path(d) / f'{name}.f32').read_bytes()
    return struct.unpack(f'<{len(b) // 4}f', b)


ref, ours = sys.argv[1], sys.argv[2]
pat = re.compile(sys.argv[3] if len(sys.argv) > 3 else '.')
ri, oi = index(ref), index(ours)
worst = 0.0
for name, ne in oi.items():
    if not pat.search(name):
        continue
    if name not in ri:
        print(f'{name:32s} missing in reference')
        continue
    a, b = load(ref, name), load(ours, name)
    n = min(len(a), len(b))
    a, b = a[len(a) - n:], b[len(b) - n:]
    d = max(abs(x - y) for x, y in zip(a, b))
    s = max(abs(x) for x in a) or 1.0
    worst = max(worst, d)
    print(f'{name:32s} n={n:8d}  max|diff|={d:.3e}  max|ref|={s:.3e}  rel={d / s:.3e}')
print(f'worst max|diff| = {worst:.3e}')
