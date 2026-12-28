"""Hand tables for the GPU triple draw solver. Writes gpu/abs.bin.

A hand is its rank multiset plus whether it is a five-card flush: 7,462 classes
covering all 2,598,960 hands. For each class this works out

- its 2-7 strength (lower wins);
- which cards to keep when drawing k, with 3, 2 or 1 draws left. The solver
  decides *how many* to draw; which ones is settled here, by maximising the
  chance of beating a well-played final hand with the remaining draws played
  well. That is an exact enumeration of replacements, not a rule of thumb;
- a bucket for the later rounds. Hands share a bucket when, for each number of
  cards they might sensibly draw, they reach the same spread of final hands.

Ignored here (not in the solver, which deals real cards): the chance that a
draw completes a flush.

With --ace-five the same for A-5 triple draw, into gpu/abs-ace.bin: the ace is low and
straights and flushes do not count, so a hand is its ranks alone, 6,175 classes. Rank 0 is
then the ace, not the deuce, here and in everything that reads the file.
"""
import itertools, sys
from math import comb
from pathlib import Path
import numpy as np

# --fine makes the larger grouping, for a 24 GB card: python abstraction.py --fine abs-fine.bin
# --groups 4096,3072,288 (with --fine) picks other sizes; the last is 48, 96, 192 or 288.
FINE = '--fine' in sys.argv
B3, B4, B6 = (2048, 1536, 288) if FINE else (1024, 384, 96)
if '--groups' in sys.argv: B3, B4, B6 = map(int, sys.argv[sys.argv.index('--groups') + 1].split(','))
ACE = '--ace-five' in sys.argv
R = 'A23456789TJQK' if ACE else '23456789TJQKA'
# How many groups the last round has for each high card, from the best one there is.
HIGH = ({48: (1, 5, 9, 12, 7, 4, 2, 2, 1), 96: (1, 5, 15, 34, 16, 8, 5, 4, 3), 192: (1, 5, 15, 35, 70, 34, 14, 8, 5), 288: (1, 5, 15, 35, 70, 84, 40, 20, 13)} if ACE else
        {48: (3, 8, 12, 8, 5, 3, 2, 2), 96: (4, 14, 34, 16, 10, 6, 4, 3), 192: (4, 14, 34, 69, 34, 16, 10, 6), 288: (4, 14, 34, 69, 84, 40, 23, 15)})[B6]
CAPS = [5, 5, 5]            # most cards drawn at draw 1, 2, 3
rng = np.random.default_rng(27)

# ---- classes -------------------------------------------------------------
C = np.array([[comb(n, k) for k in range(6)] for n in range(20)])
def msidx(s):               # s: (..., 5) ranks ascending
    return sum(C[s[..., i] + i, i + 1] for i in range(5))
ms = np.array([m for m in itertools.combinations_with_replacement(range(13), 5) if m[0] != m[4]])
distinct = (np.diff(ms, axis=1) > 0).all(1)
NM = len(ms)
suited = ms[distinct][:0] if ACE else ms[distinct]   # the flushes, where they are hands of their own
ranks = np.vstack([ms, suited]).astype(np.int64)
flush = np.r_[np.zeros(NM, bool), np.ones(len(suited), bool)]
NC = len(ranks)
counts = np.stack([(ranks == r).sum(1) for r in range(13)], 1)
combos = np.prod(C[4][counts], axis=1)
if not ACE: combos -= 4 * np.r_[distinct, np.zeros(NC - NM, bool)]; combos[flush] = 4
assert NC == (6175 if ACE else 7462) and combos.sum() == 2598960
cid = np.full(2 * 6188, 65535, np.uint16)
cid[msidx(ranks) + 6188 * flush] = np.arange(NC)
if ACE: cid[msidx(ms[distinct]) + 6188] = np.arange(NM)[distinct]
plain = np.full(6188, -1); plain[msidx(ms)] = np.arange(NM)

# ---- strength ------------------------------------------------------------
def score(r, fl):
    c = sorted(((int((r == x).sum()), int(x)) for x in set(r.tolist())), reverse=True)
    shape = tuple(n for n, _ in c)
    cat = {(4, 1): 7, (3, 2): 6, (3, 1, 1): 3, (2, 2, 1): 2, (2, 1, 1, 1): 1}.get(shape)
    if cat is None:
        st = r[4] - r[0] == 4
        cat = 0 if ACE else 8 if st and fl else 5 if fl else 4 if st else 0
    return (cat,) + tuple(x for _, x in c)
sc = [score(r, f) for r, f in zip(ranks, flush)]
order = {s: i for i, s in enumerate(sorted(set(sc)))}
strength = np.array([order[s] for s in sc])
NS = len(order)

# ---- every draw, enumerated ----------------------------------------------
trans = {}                  # k -> list of (mask, idx[NC,m], w[NC,m])
for k in range(1, 6):
    new = np.array(list(itertools.combinations_with_replacement(range(13), k)))
    nc = np.stack([(new == r).sum(1) for r in range(13)], 1)
    left = 4 - counts
    w = np.ones((NC, len(new)))
    for r in range(13):
        w *= C[left[:, r]][:, nc[:, r]]
    w = (w / comb(47, k)).astype(np.float32)
    assert np.allclose(w.sum(1), 1)
    trans[k] = []
    for keep in itertools.combinations(range(5), 5 - k):
        h = np.concatenate([np.broadcast_to(ranks[:, None, list(keep)], (NC, len(new), 5 - k)),
                            np.broadcast_to(new[None], (NC, len(new), k))], 2)
        idx = plain[msidx(np.sort(h, axis=2))]
        assert (idx[w > 0] >= 0).all()
        trans[k].append((sum(1 << i for i in keep), idx.astype(np.int16), w))

def expect(k, U):           # value of each keep; (keeps, NC)
    return np.stack([(w * U[idx]).sum(1) for _, idx, w in trans[k]])

def dp(U0):
    U, keep, Q, U_ = U0, [None] * 3, [None] * 3, [U0]
    for d in (2, 1, 0):
        q = np.full((6, NC), -1.0); kp = np.zeros((6, NC), int)
        q[0] = U
        for k in range(1, 6):
            e = expect(k, U); kp[k] = e.argmax(0); q[k] = e.max(0)
        keep[d], Q[d] = kp, q
        U = q[:CAPS[d] + 1].max(0); U_.append(U)
    return keep, Q, U_

def push(dist, d, keep, Q): # one draw, played best
    best = Q[d][:CAPS[d] + 1].argmax(0)
    out = dist * (best == 0)
    for k in range(1, CAPS[d] + 1):
        for j, (_, idx, w) in enumerate(trans[k]):
            sel = (best == k) & (keep[d][k] == j)
            np.add.at(out, idx[sel].astype(int), dist[sel, None] * w[sel])
    return out

start = combos / combos.sum()
final = start
for it in range(6):
    byS = np.bincount(strength, final, NS)
    better = np.cumsum(byS) - byS
    U0 = (1 - better - byS / 2)[strength]
    keep, Q, U = dp(U0)
    dists = [start]
    for d in range(3): dists.append(push(dists[-1], d, keep, Q))
    move = np.abs(dists[-1] - final).sum() if it else 1
    final = dists[-1]
print(f'final-hand distribution settled to {move:.4f}')

# ---- buckets -------------------------------------------------------------
cdf = np.cumsum(np.bincount(strength, final, NS))
cuts = [np.searchsorted(cdf, x) for x in (.02, .06, .12, .2, .3, .4, .5, .6, .75, .9)]
F0 = np.column_stack([strength <= c for c in cuts] + [2 * U0]).astype(float)
def feats(F, d):            # spread of final hands for each k at draw d
    out = np.zeros((6, NC, F.shape[1])); out[0] = F
    for k in range(1, CAPS[d] + 1):
        for j, (_, idx, w) in enumerate(trans[k]):
            sel = keep[d][k] == j
            out[k][sel] = np.einsum('nm,nmf->nf', w[sel], F[idx[sel]])
    return out
def played(X, d):
    return X[Q[d][:CAPS[d] + 1].argmax(0), np.arange(NC)]
X1 = feats(F0, 2); F1 = played(X1, 2)
X2 = feats(F1, 1)

def cluster(X, d, dist, K):
    q = Q[d][:CAPS[d] + 1]; rel = np.exp(-(q.max(0) - q) / .08)
    Z = np.concatenate([X[k] * np.sqrt(rel[k])[:, None] for k in range(len(q))] + [3 * q.T * rel.T], 1)
    wt = np.sqrt(dist + 1e-9)
    cen = Z[rng.choice(NC, 1, p=wt / wt.sum())]
    near = ((Z - cen[0]) ** 2).sum(1)
    for _ in range(K - 1):
        p = near * wt; c = Z[rng.choice(NC, p=p / p.sum())]
        cen = np.vstack([cen, c]); near = np.minimum(near, ((Z - c) ** 2).sum(1))
    for _ in range(25):
        D = (Z ** 2).sum(1)[:, None] - 2 * Z @ cen.T + (cen ** 2).sum(1)
        a = D.argmin(1); m = np.bincount(a, wt, K)
        new = np.stack([np.bincount(a, wt * Z[:, j], K) for j in range(Z.shape[1])], 1)
        cen = np.where(m[:, None] > 0, new / np.maximum(m, 1e-30)[:, None], cen)
    err = np.sqrt((dist * D.min(1)).sum() / (dist @ ((Z - dist @ Z) ** 2)).sum())
    print(f'{K} buckets before draw {d + 1}: {100 * err:.2f}% of the spread is lost')
    return a
bk3 = cluster(X2, 1, dists[1], B3)
bk4 = cluster(X1, 2, dists[2], B4)

# Final hands: 7s, 8s and 9s each on their own, then coarser by high card.
bk6 = np.full(NC, B6 - 1); at = 0
S = {s: order[s] for s in order}
for top, n in zip(range(13 - len(HIGH), 13), HIGH):
    st = np.array(sorted(S[s] for s in S if s[0] == 0 and s[1] == top))
    for j, x in enumerate(st): bk6[strength == x] = at + j * n // len(st)
    at += n
pairs = np.array([s[1] if s[0] == 1 else -1 for s in sc])
for j, (lo, hi) in enumerate(((0, 2), (3, 5), (6, 8), (9, 12))):
    bk6[(pairs >= lo) & (pairs <= hi)] = at + j
assert at + 5 == B6

masks = np.zeros((3, NC, 6), np.uint8); masks[:, :, 0] = 31
for d in range(3):
    for k in range(1, 6):
        masks[d, :, k] = np.array([m for m, _, _ in trans[k]])[keep[d][k]]
with open(Path(__file__).parent / (sys.argv[sys.argv.index('--fine') + 1] if FINE else 'abs-ace.bin' if ACE else 'abs.bin'), 'wb') as f:
    np.array([NC, B3, B4, B6], np.uint32).tofile(f)
    cid.tofile(f); strength.astype(np.uint16).tofile(f)
    for b in (bk3, bk4, bk6): b.astype(np.uint16).tofile(f)
    masks.tofile(f)
    combos.astype(np.uint32).tofile(f); ranks.astype(np.uint8).tofile(f)

def show(txt, d=0):
    r = np.sort([R.index(c) for c in txt]); i = cid[msidx(r)]
    print(txt, ' '.join(f'd{k}:{"".join(R[ranks[i][p]] for p in range(5) if masks[d, i, k] >> p & 1)}={Q[d][k, i]:.3f}'
                        for k in range(CAPS[d] + 1)))
if '--show' in sys.argv:
    for t in ('A2345', '23456', 'A2347', 'A238K', '2345K', 'A234K', 'AA345', 'AA23K', '23KKQ', '2468T', '9TJQK', 'A239T') if ACE else ('23457', '23458', '2347K', '3458K', '2345K', '2278K', '23KKQ', '2468T', '22233', '789TK', '2389T'): show(t)
    print('last draw:')
    for t in ('A238T', 'A237T', 'A236J', '2367Q') if ACE else ('2389T', '2347T', '2347J', '2346Q', '2378J'): show(t, 2)
