/**
 * Makes the tables of badeucey and badacey small for a site. They have a line for each of the 2,598,960 hands, but hands that differ only in
 * which suit is which are alike: 134,459 patterns. Only those are sent, and the browser puts the rest back, exactly as it was.
 */
const HANDS = 2598960; const PATTERNS = 134459; const HEAD = 32;
const C = Array.from({ length: 53 }, () => new Int32Array(6)); for (let n = 0; n < 53; n += 1) for (let k = 0; k < 6; k += 1) C[n][k] = k === 0 ? 1 : n === 0 ? 0 : C[n - 1][k - 1] + C[n - 1][k];
const ORDERS = []; for (let a = 0; a < 4; a += 1) for (let b = 0; b < 4; b += 1) for (let c = 0; c < 4; c += 1) if (a !== b && b !== c && a !== c) ORDERS.push([a, b, c, 6 - a - b - c]);

/** Calls each(p, i, at) for every hand i of every pattern p, once: at[k] is where the k-th card of the pattern's first hand is in hand i, both sorted. */
function every(each) {
  const seen = new Uint8Array(HANDS); const c = new Int32Array(5); const h = new Int32Array(5); const at = new Int32Array(5); let p = 0; let i = 0; const [, C1, C2, C3, C4, C5] = [0, 1, 2, 3, 4, 5].map((k) => Int32Array.from(C, (x) => x[k]));
  for (c[4] = 4; c[4] < 52; c[4] += 1) for (c[3] = 3; c[3] < c[4]; c[3] += 1) for (c[2] = 2; c[2] < c[3]; c[2] += 1) for (c[1] = 1; c[1] < c[2]; c[1] += 1) for (c[0] = 0; c[0] < c[1]; c[0] += 1, i += 1) {
    if (seen[i]) continue;
    for (const o of ORDERS) {
      for (let k = 0; k < 5; k += 1) { const x = (c[k] & ~3) | o[c[k] & 3]; let j = k; for (; j && h[j - 1] > x; j -= 1) h[j] = h[j - 1]; h[j] = x; }
      const to = C1[h[0]] + C2[h[1]] + C3[h[2]] + C4[h[3]] + C5[h[4]]; if (seen[to]) continue; seen[to] = 1;
      for (let k = 0; k < 5; k += 1) { const x = (c[k] & ~3) | o[c[k] & 3]; at[k] = h[0] === x ? 0 : h[1] === x ? 1 : h[2] === x ? 2 : h[3] === x ? 3 : 4; } each(p, to, at);
    }
    p += 1;
  }
  return p;
}
/** The keep table's entry k of a pattern's first hand, for the same cards in another hand of it. */
const moved = (k, at) => { let y = 0; for (let q = 0; q < 5; q += 1) if (k >> q & 1) y |= 1 << at[q]; return y; };
/** Where the tables lie in early.bin: split.js. */
const places = (x) => { const NC = new Uint32Array(x.slice(0, HEAD).buffer)[2]; const kept = HEAD + 2 * HANDS + 10 * NC; return { kept, rest: kept + 12 * HANDS }; };

/** early.bin made small. Where a hand's keep table is not what its pattern's says, as when two pairs of cards are as good, it is listed. */
export function shrink(x) {
  const { kept, rest } = places(x); const cid = new Uint16Array(x.slice(HEAD, HEAD + 2 * HANDS).buffer); const one = new Uint16Array(PATTERNS); const keep = new Uint8Array(12 * PATTERNS); const met = new Uint8Array(PATTERNS); const odd = [];
  every((p, i, at) => {
    if (!met[p]) { met[p] = 1; one[p] = cid[i]; for (let j = 0; j < 12; j += 1) keep[j * PATTERNS + p] = x[kept + 12 * i + j]; return; }
    if (cid[i] !== one[p]) throw new Error('hands that differ in suits alone are not alike in this solve');
    for (let j = 0; j < 12; j += 1) if (moved(keep[j * PATTERNS + p], at) !== x[kept + 12 * i + j]) odd.push(12 * i + j);
  });
  odd.sort((a, b) => a - b); const n = odd.length; const far = new Uint8Array(5 * n); odd.forEach((k, i) => { const by = k - (i ? odd[i - 1] : 0); for (let b = 0; b < 4; b += 1) far[b * n + i] = by >> 8 * b & 255; far[4 * n + i] = x[kept + k]; });
  const parts = [x.subarray(0, HEAD), new Uint8Array(Uint32Array.of(n, x.length).buffer), new Uint8Array(one.buffer), keep, far, x.subarray(HEAD + 2 * HANDS, kept), x.subarray(rest)]; const out = new Uint8Array(parts.reduce((t, y) => t + y.length, 0)); let to = 0; for (const y of parts) { out.set(y, to); to += y.length; } return out;
}

/** And back. */
export function restore(y) {
  const [n, size] = new Uint32Array(y.slice(HEAD, HEAD + 8).buffer); const x = new Uint8Array(size); x.set(y.subarray(0, HEAD)); const { kept, rest } = places(x); let from = HEAD + 8; const take = (k) => { from += k; return y.subarray(from - k, from); };
  const one = new Uint16Array(take(2 * PATTERNS).slice().buffer); const keep = take(12 * PATTERNS); const far = take(5 * n); const cid = new Uint16Array(x.buffer, HEAD, HANDS);
  every((p, i, at) => { cid[i] = one[p]; for (let j = 0; j < 12; j += 1) x[kept + 12 * i + j] = moved(keep[j * PATTERNS + p], at); });
  for (let i = 0, k = 0; i < n; i += 1) { k += far[i] + far[n + i] * 256 + far[2 * n + i] * 65536 + far[3 * n + i] * 16777216; x[kept + k] = far[4 * n + i]; }
  x.set(take(kept - HEAD - 2 * HANDS), HEAD + 2 * HANDS); x.set(y.subarray(from), rest); return x;
}
