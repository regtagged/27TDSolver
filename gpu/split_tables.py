"""Hand tables for the split-pot draw games. Writes gpu/abs-badeucey.bin or gpu/abs-badacey.bin.

    python gpu/split_tables.py badeucey      # half to the best 2-7 hand, half to the best badugi, aces high in both
    python gpu/split_tables.py badacey       # half to the best A-5 hand, half to the best badugi, aces low in both
    python gpu/split_tables.py badeucey --fold 6144    # writes gpu/fold-badeucey.bin instead: those classes in 6,144 groups, for limit.cu

abstraction.py works from ranks. Here suits count for every hand, so it works from the 2,598,960 hands themselves,
in the order of their cards: card = rank * 4 + suit, rank 0 a deuce in badeucey and an ace in badacey.

- Five cards make a badugi of the best one to four of them of different ranks and suits. Its value runs from 0, the
  best four, to 1,091, a king (or an ace) alone. The low hand's value is abs.bin's, or abs-ace.bin's.
- Which cards to keep when drawing k is settled here, to win the most of the pot from a well-played final hand with the
  draws left played well: every card that can come is counted, those thrown away left out.
- Hands are one class when they have the same ranks, badugi and flush, and every draw is worth the same to them within
  TOL of the pot. The later rounds group those classes by the spread of final hands they reach, both halves together.
"""
import itertools, sys, time
from math import comb
from pathlib import Path
import numpy as np

game = sys.argv[1] if len(sys.argv) > 1 else ''
if game not in ('badeucey', 'badacey'): sys.exit(__doc__)
opt = lambda name, x: type(x)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else x
ACE = game == 'badacey'; TOL = opt('--tol', .03); FOLD = opt('--fold', 0)
B3, B4, B6 = map(int, opt('--groups', '512,256,64').split(','))
R = 'A23456789TJQK' if ACE else '23456789TJQKA'
rng = np.random.default_rng(27); t0 = time.time(); here = Path(__file__).parent
say = lambda *x: print(f'{time.time() - t0:4.0f}s', *x, flush=True)

# ---- hands, by the cards they hold ----------------------------------------
C = np.array([[comb(n, k) for k in range(6)] for n in range(53)], np.int64); RAW = comb(52, 5)
H = np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(52), 5)), np.uint8, 5 * RAW).reshape(-1, 5)
index = lambda h: sum(C[h[..., i], i + 1] for i in range(h.shape[-1]))
H = H[np.argsort(index(H))]; assert (index(H[::9973]) == np.arange(RAW)[::9973]).all()
MASKS = {k: [m for m in range(32) if bin(m).count('1') == k] for k in range(6)}
pos = lambda m: [i for i in range(5) if m >> i & 1]
SUB = {m: index(H[:, pos(m)]).astype(np.int32) if m else np.zeros(RAW, np.int32) for m in range(32)}

# ---- values ----------------------------------------------------------------
rk, su = (H >> 2).astype(np.int64), H & 3
b = np.fromfile(here / ('abs-ace.bin' if ACE else 'abs.bin'), np.uint8); nc = int(np.frombuffer(b[:4], np.uint32)[0])
cid0 = np.frombuffer(b[16:16 + 24752], np.uint16); st0 = np.frombuffer(b[16 + 24752:16 + 24752 + 2 * nc], np.uint16)
ms = sum(C[rk[:, i] + i, i + 1] for i in range(5)); flush = (su == su[:, :1]).all(1)
low = st0[cid0[ms + 6188 * flush]].astype(np.int64)
bad = np.full(RAW, 9999); at = 0
for size in (4, 3, 2, 1):
    for m in MASKS[size]:
        p = pos(m); ok = np.ones(RAW, bool)
        for i, j in itertools.combinations(p, 2): ok &= (rk[:, i] != rk[:, j]) & (su[:, i] != su[:, j])
        v = at + sum(C[rk[:, q], i + 1] for i, q in enumerate(p)); bad = np.where(ok & (v < bad), v, bad)
    at += comb(13, size)
assert at == 1092 and bad.max() < 1092
NL = int(low.max()) + 1

# ---- hands alike but for the names of the suits -----------------------------
least = np.arange(RAW)
for s in itertools.permutations(range(4)):
    h = np.sort((H & 0xFC) | np.array(s, np.uint8)[su], 1); least = np.minimum(least, index(h))
reps, iso, combos = np.unique(least, return_inverse=True, return_counts=True); N = len(reps)
assert N == 134459 and combos.sum() == RAW
say(f'{N} hands apart from the names of the suits')

# ---- every draw, counted -----------------------------------------------------
def sums(U):                # over all hands that hold each set of cards
    x = U[iso]; T = {}
    for k in range(1, 5): T[k] = sum(np.bincount(SUB[m], x, comb(52, k)) for m in MASKS[k])
    T[0] = np.array([x.sum()]); T[5] = x; return T
def after(T, m, rows):      # mean over what comes to the cards in m, none of them thrown away or held
    k = 5 - bin(m).count('1'); out = 0; rest = 31 & ~m; J = rest
    while True:
        out = out + (-1) ** bin(J).count('1') * T[bin(m | J).count('1')][SUB[m | J][rows] if m | J != 31 else rows]
        if not J: break
        J = (J - 1) & rest
    return out / comb(47, k)
def draws(T, rows, U):      # value of drawing 0 to 5, and which cards that keeps
    q = np.zeros((6, len(rows))); keep = np.zeros((6, len(rows)), np.uint8); q[0] = U; keep[0] = 31
    for k in range(1, 6):
        e = np.stack([after(T, m, rows) for m in MASKS[5 - k]]); j = (e > e.max(0) - 1e-9).argmax(0)
        q[k] = e[j, np.arange(len(rows))]; keep[k] = np.array(MASKS[5 - k])[j]
    return q, keep

lowR, badR = low[reps], bad[reps]; final = combos / RAW; start = final
def share(x, n, w): c = np.bincount(x, w, n); return (1 - (np.cumsum(c) - c) - c / 2)[x]
for it in range(6):
    U0 = (share(lowR, NL, final) + share(badR, 1092, final)) / 2; U = U0; Q = [None] * 3; K = [None] * 3; Ts = [None] * 3
    for d in (2, 1, 0): Ts[d] = sums(U); Q[d], K[d] = draws(Ts[d], reps, U); U = Q[d].max(0)
    dists = [start]
    for d in range(3):
        best = Q[d].argmax(0); w = dists[-1]; to = np.zeros(RAW)
        for m in range(31):
            on = (best > 0) & (K[d][best, np.arange(N)] == m)
            if on.any(): n = bin(m).count('1'); M = np.bincount(SUB[m][reps[on]], w[on], comb(52, n)) / comb(52 - n, 5 - n); to += sum(M[SUB[x]] for x in MASKS[n])
        dists.append(np.bincount(iso, to, N) + w * (best == 0))
    move = np.abs(dists[-1] - final).sum(); final = dists[-1]
say(f'final hands settled to {move:.4f}, {final.sum():.4f} in all; a hand dealt is worth {(start * U).sum():.3f} of the pot')

# ---- classes -------------------------------------------------------------------
key = (ms[reps] * 1092 + badR) * 2 + (flush[reps] if not ACE else 0); near = [np.exp(-(q.max(0) - q) / .08) for q in Q]
X = np.concatenate([(q * n)[:5] for q, n in zip(Q, near)]).T; by = np.lexsort((X[:, 1], key)); cls = np.zeros(N, np.int64); NC = 0
edge = np.flatnonzero(np.r_[True, np.diff(key[by]) != 0, True])
for a, z in zip(edge[:-1], edge[1:]):
    left = by[a:z]
    while len(left):
        lead = left[combos[left].argmax()]; got = np.abs(X[left] - X[lead]).max(1) < TOL; cls[left[got]] = NC; NC += 1; left = left[~got]
assert NC < 65536
say(f'{len(edge) - 1} by ranks, badugi and flush; {NC} classes')
one = np.zeros(NC, np.int64); one[cls[::-1]] = np.arange(N)[::-1]; mean = lambda x, w: np.bincount(cls, x * w, NC) / np.maximum(np.bincount(cls, w, NC), 1e-300)

# ---- groups for the later rounds -------------------------------------------------
def cuts(x, n, at): c = np.cumsum(np.bincount(x, final, n)); return [x <= np.searchsorted(c, a) for a in at]
A, B = cuts(lowR, NL, (.03, .08, .15, .25, .38, .52, .7, .88)), cuts(badR, 1092, (.03, .08, .15, .25, .38, .52, .7, .88))
F0 = np.column_stack(A + B + [A[i] & B[j] for i, j in ((1, 1), (3, 3), (5, 5), (1, 4), (4, 1))] + [2 * U0]).astype(float)
def feats(F, d):
    out = np.zeros((6, N, F.shape[1])); out[0] = F; rows = np.arange(N)
    for f in range(F.shape[1]):
        T = sums(F[:, f])
        for k in range(1, 6):
            for m in MASKS[5 - k]:
                on = K[d][k] == m
                if on.any(): out[k][on, f] = after(T, m, reps[on])
    return out
def group(Z, w, K_):        # k-means, weighted
    cen = Z[rng.choice(len(Z), 1, p=w / w.sum())]; dist = ((Z - cen[0]) ** 2).sum(1)
    for _ in range(K_ - 1): p = dist * w; c = Z[rng.choice(len(Z), p=p / p.sum())]; cen = np.vstack([cen, c]); dist = np.minimum(dist, ((Z - c) ** 2).sum(1))
    for _ in range(25):
        D = (Z ** 2).sum(1)[:, None] - 2 * Z @ cen.T + (cen ** 2).sum(1); a = D.argmin(1); m = np.bincount(a, w, K_)
        cen = np.where(m[:, None] > 0, np.stack([np.bincount(a, w * Z[:, j], K_) for j in range(Z.shape[1])], 1) / np.maximum(m, 1e-30)[:, None], cen)
    return a
def cluster(X, d, dist, K_):
    rel = near[d]; Z = np.concatenate([X[k] * np.sqrt(rel[k])[:, None] for k in range(6)] + [3 * Q[d].T * rel.T], 1)
    m = np.bincount(cls, dist, NC); w = dist + 1e-12; Z = np.stack([mean(Z[:, j], w) for j in range(Z.shape[1])], 1); a = group(Z, np.sqrt(m + 1e-9), K_)
    cen = np.stack([np.bincount(a, m * Z[:, j], K_) for j in range(Z.shape[1])], 1) / np.maximum(np.bincount(a, m, K_), 1e-30)[:, None]
    say(f'{K_} groups before draw {d + 1}: {100 * np.sqrt((m * ((Z - cen[a]) ** 2).sum(1)).sum() / (m * ((Z - m @ Z / m.sum()) ** 2).sum(1)).sum()):.2f}% of the spread is lost'); return a
X1 = feats(F0, 2); F1 = X1[Q[2].argmax(0), np.arange(N)]; X2 = feats(F1, 1); say('spreads of final hands')
bk3, bk4 = cluster(X2, 1, dists[1], B3), cluster(X1, 2, dists[2], B4)
fine = lambda x, n: (1 - share(x, n, final)) ** .7; Y = np.column_stack([fine(lowR, NL)[one], fine(badR, 1092)[one]]); m6 = np.bincount(cls, final, NC); bk6 = group(Y, np.sqrt(m6 + 1e-9), B6)

# ---- fewer kinds of hand, for a solve that keeps every history ------------------------
# The same groups in every round, so they go by all three draws at once, and 128 for the last bets by the two halves of the pot.
if FOLD:
    X3 = feats(X2[Q[1].argmax(0), np.arange(N)], 0); parts = []
    for d, x in ((0, X3), (1, X2), (2, X1)): r = np.sqrt(near[d]); parts += [x[k] * r[k][:, None] * (dists[d] > 0).mean() for k in range(6)] + [3 * Q[d].T * near[d].T]
    ends = np.column_stack([fine(lowR, NL), fine(badR, 1092)]); parts.append(ends * .7); Z = np.concatenate(parts, 1)
    w = np.bincount(cls, sum(dists[:3]) + final, NC) + 1e-12; Z = np.stack([mean(Z[:, j], sum(dists[:3]) + 1e-15) for j in range(Z.shape[1])], 1); m = w / w.sum(); Z -= m @ Z
    val, vec = np.linalg.eigh((Z * m[:, None]).T @ Z); at = val > val.max() * 1e-6; Y6 = Z @ vec[:, at]; say(f'{Z.shape[1]} measures of a hand, {at.sum()} that matter')
    def many(Z, w, K_):
        Z = Z.astype(np.float32); p = w / w.sum(); pick = rng.choice(len(Z), 1, p=p); dist = ((Z - Z[pick[0]]) ** 2).sum(1); cen = [Z[pick[0]]]
        while len(cen) < K_:                                      # several at a time, far apart by chance
            p = dist * w; new = rng.choice(len(Z), min(64, K_ - len(cen)), replace=False, p=p / p.sum()); cen += list(Z[new]); D = (Z ** 2).sum(1)[:, None] - 2 * Z @ Z[new].T + (Z[new] ** 2).sum(1); dist = np.maximum(np.minimum(dist, D.min(1)), 0); dist[new] = 0
        cen = np.array(cen)
        for _ in range(12):
            a = np.concatenate([(-2 * z @ cen.T + (cen ** 2).sum(1)).argmin(1) for z in np.array_split(Z, 12)]); m = np.bincount(a, w, K_)
            cen = np.where(m[:, None] > 0, np.stack([np.bincount(a, w * Z[:, j], K_) for j in range(Z.shape[1])], 1) / np.maximum(m, 1e-30)[:, None], cen).astype(np.float32)
        return a
    a = many(Y6, np.sqrt(m), FOLD); worth = mean(Q[0].max(0) + Q[1].max(0) + Q[2].max(0), sum(dists[:3]) + 1e-15)
    def ranked(a, v, w): n = a.max() + 1; o = np.argsort(-np.bincount(a, w * v, n) / np.maximum(np.bincount(a, w, n), 1e-30)); o = o[np.bincount(a, minlength=n)[o] > 0]; r = np.zeros(n, np.int64); r[o] = np.arange(len(o)); return r[a], len(o)     # best first
    a, n = ranked(a, worth, m); cen = np.stack([np.bincount(a, m * Y6[:, j], n) for j in range(Y6.shape[1])], 1) / np.bincount(a, m, n)[:, None]
    say(f'{n} groups for every round: {100 * np.sqrt((m * ((Y6 - cen[a]) ** 2).sum(1)).sum() / (m * (Y6 ** 2).sum(1)).sum()):.2f}% of the spread is lost')
    e, n6 = ranked(group(Y, np.sqrt(m6 + 1e-9), 128), mean(U0, final + 1e-15), m6 + 1e-12)
    with open(here / f'fold-{game}.bin', 'wb') as f: np.array([NC, n, n6], np.uint32).tofile(f); a.astype(np.uint16).tofile(f); e.astype(np.uint16).tofile(f)
    say(f'wrote fold-{game}.bin: {n} groups, {n6} for the last bets'); sys.exit()

# ---- which cards to keep, for every hand as it lies ---------------------------------
keep = np.zeros((RAW, 3, 4), np.uint8)
for a in range(0, RAW, 400000):
    rows = np.arange(a, min(a + 400000, RAW))
    for d in range(3): keep[rows, d] = draws(Ts[d], rows, 0)[1][1:5].T
say('which cards to keep')
out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else here / f'abs-{game}.bin'
with open(out, 'wb') as f:
    np.array([0, 1, NC, B3, B4, B6, RAW, 2 if ACE else 1], np.uint32).tofile(f); cls[iso].astype(np.uint16).tofile(f)
    for x in (lowR[one], badR[one], bk3, bk4, bk6): x.astype(np.uint16).tofile(f)
    keep.tofile(f); np.bincount(cls, combos, NC).astype(np.uint32).tofile(f); H[reps[one]].tofile(f)
say(f'wrote {out}')

def show(txt, d=0):
    h = np.sort([R.index(c[0]) * 4 + 'shdc'.index(c[1]) for c in txt.split()]); i = int(index(h)); r = iso[i]; nm = lambda m: ''.join(R[h[j] >> 2] + 'shdc'[h[j] & 3] for j in range(5) if m >> j & 1)
    print(f'{txt}: low {low[i]} badugi {bad[i]};', ' '.join(f'd{k}:{nm(31 if not k else keep[i, d, k - 1] if k < 5 else 0)}={Q[d][k, r]:.3f}' for k in range(5)))
top = '2s 3h 4d 5c 7s' if not ACE else 'As 2h 3d 4c 5s'
for t in [top] + (['2s 3h 4d 5c Ks', '2s 3s 4s 5s 7h', '2s 3h 4d 7s 8h', '2s 3h 7d Kc Ks', '9s Th Jd Qc Kc', '2s 3h 4d 5c 6s'] if not ACE else ['As 2h 3d 4c Ks', 'As 2s 3s 4s 5h', 'As 2h 3d 6s 8h', 'As 2h 7d Kc Ks', '9s Th Jd Qc Kc']): show(t)
print('last draw:'); [show(t, 2) for t in ('2s 3h 4d 7c 9s', '2s 3h 4d 8d 9s', '2s 3s 4d 7c 8h')]
