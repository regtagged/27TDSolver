"""Turns the solver's preflop CSV into readable ranges. python gpu/summary.py range.csv"""
import csv, sys
from collections import defaultdict
R = '23456789TJQKA'
rows = [r for r in csv.DictReader(open(sys.argv[1]))]
NODES = ['Button opens', 'BB after a limp', 'BB facing a raise', 'Button facing a 3-bet', 'BB facing a 4-bet',
         'Button, limped, facing a raise', 'BB, raised a limp, facing a 3-bet', 'Button, limp-3-bet, capped']
val = {'fold': 'ev_fold', 'call': 'ev_call', 'raise': 'ev_raise'}

def straight(r): return len(set(r)) == 5 and R.index(r[0]) - R.index(r[4]) == 4
def group(r):
    """How a player would name it: pat low, or the draw to its best cards."""
    h = r['hand']; d = sorted(set(h), key=R.index); low = [c for c in d if R.index(c) <= 6]
    if len(d) == 5 and r['flush'] == '0' and not straight(h) and R.index(h[0]) <= 8: return f'0 pat {h[0]}'
    if len([c for c in d if R.index(c) <= 6]) >= 4: k = 1
    elif len(low) == 3: k = 2
    elif len(low) == 2: k = 3
    else: k = 4
    keep = ''.join(reversed(low[:5 - k])) if k < 4 else ''
    return f'{k} draw {k} {keep}' if k < 4 else '4 one low card or none'

def table(node, by):
    acc = defaultdict(lambda: [0.0] * 5)
    for r in rows:
        if int(r['node']) != node: continue
        n = int(r['combos']); a = acc[by(r)]; a[0] += n
        for i, k in enumerate(('fold', 'call', 'raise')): a[1 + i] += n * float(r[k])
        a[4] += n * sum(float(r[k]) * float(r[val[k]]) for k in val)
    return acc

for n in range(8):
    t = table(n, lambda r: 'all')['all']
    print(f'{NODES[n]:36s} fold {t[1]/t[0]:6.1%}  call/check {t[2]/t[0]:6.1%}  raise {t[3]/t[0]:6.1%}   (share of all dealt hands)')
for n in (0, 2):
    print(f'\n{NODES[n]}\n  {"hand":26s} dealt   fold   call  raise   EV bb')
    for k, a in sorted(table(n, group).items()):
        print(f'  {k[2:]:26s} {a[0]/2598960:5.2%} {a[1]/a[0]:6.1%} {a[2]/a[0]:6.1%} {a[3]/a[0]:6.1%}  {a[4]/a[0]:+.2f}')
