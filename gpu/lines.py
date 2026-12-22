"""Readable pre-draw ranges from tdn's CSV. python3 gpu/lines.py range.csv [line]"""
import csv, sys
from collections import defaultdict
R = '23456789TJQKA'
def group(r):
    h = r['hand']; d = sorted(set(h), key=R.index); low = [c for c in d if R.index(c) <= 6]
    st = len(d) == 5 and R.index(h[0]) - R.index(h[4]) == 4
    if len(d) == 5 and r['flush'] == '0' and not st and R.index(h[0]) <= 8: return f'0 pat {h[0]}'
    k = max(1, 5 - len(low))
    return f'{k} draw {k} ' + ''.join(reversed(low[:5 - k])) if k < 4 else '4 one low card or none'
rows = list(csv.DictReader(open(sys.argv[1]))); want = sys.argv[2] if len(sys.argv) > 2 else None
A = defaultdict(lambda: [0.0] * 5)
for r in rows:
    if want and r['line'].strip() != want: continue
    n = int(r['combos']); p = [float(r[k]) for k in ('fold', 'call', 'raise')]
    a = A[group(r) if want else (r['line'].strip(), r['seat'])]; a[0] += n
    for i in range(3): a[1 + i] += n * p[i]; a[4] += n * p[i] * float(r[('ev_fold', 'ev_call', 'ev_raise')[i]])
for k, a in (sorted(A.items()) if want else A.items()):
    name = k[2:] if want else f'{k[0]:34s} {k[1]:3s}'
    print(f'{name:24s} fold {a[1]/a[0]:6.1%}  call {a[2]/a[0]:6.1%}  raise {a[3]/a[0]:6.1%}  EV {a[4]/a[0]:+.2f}')
