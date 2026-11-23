#!/usr/bin/env python3
"""Compare two f32 logit dumps: max abs diff, KL(p_ref || p_test), top-k agreement and the ranks around 10."""
import math, struct, sys

def load(p):
    b = open(p, 'rb').read()
    return list(struct.unpack(f'<{len(b)//4}f', b))

def softmax(v):
    m = max(v)
    e = [math.exp(x - m) for x in v]
    s = sum(e)
    return [x / s for x in e]

a, b = load(sys.argv[1]), load(sys.argv[2])
n = min(len(a), len(b))
a, b = a[:n], b[:n]
pa, pb = softmax(a), softmax(b)
kl = sum(p * (math.log(p) - math.log(max(q, 1e-30))) for p, q in zip(pa, pb) if p > 0)
ta = sorted(range(n), key=lambda i: -a[i])[:20]
tb = sorted(range(n), key=lambda i: -b[i])[:20]
print(f'max|d|={max(abs(x - y) for x, y in zip(a, b)):.4f}  KL={kl:.6f}  top1 {ta[0]} vs {tb[0]}  '
      f'top10 overlap {len(set(ta[:10]) & set(tb[:10]))}/10  top20 overlap {len(set(ta) & set(tb))}/20')
if '-v' in sys.argv:
    print('rank  ref(id logit p)            test(id logit p)')
    for r in range(12):
        print(f'{r+1:4d}  {ta[r]:7d} {a[ta[r]]:8.3f} {pa[ta[r]]:.2e}   {tb[r]:7d} {b[tb[r]]:8.3f} {pb[tb[r]]:.2e}')
