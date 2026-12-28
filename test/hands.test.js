/** The ranked starting hands that trainer/hands.html shows, made by gpu/hands.cu and gpu/hands-pack.mjs. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gunzipSync } from 'node:zlib';
import { badugi, group } from '../gpu/hands-pack.mjs';

const cards = (t, R) => Uint8Array.from(t.split(' ').map((c) => R.indexOf(c[0]) * 4 + 'shdc'.indexOf(c[1])).sort((a, b) => a - b)); const HIGH = '23456789TJQKA'; const LOW = 'A23456789TJQK';
const bits = (m) => m.toString(2).replaceAll('0', '').length;

test('the best badugi in a hand is the one with most cards, then the lowest', () => {
  const of = (t, R) => { const h = cards(t, R); const m = badugi(h); return [...h].filter((_, i) => m >> i & 1).map((c) => R[c >> 2]).join(''); };
  assert.equal(of('7s 5s 4h 3d 2c', HIGH), '2345'); assert.equal(of('As 2s 3h 4h', LOW), 'A3'); assert.equal(of('Ks Kh Kd Kc', LOW), 'K'); assert.equal(of('9s 8h 5h 2d 2c', HIGH), '259');
});

test('hands are listed together only where the suits that differ do not matter', () => {
  const same = (game, a, b, keep, R) => group(game, cards(a, R), keep) === group(game, cards(b, R), keep);
  assert.ok(same('ace-five', '5s 4s 3s 2s As', '5s 4h 3d 2c As', 31, LOW)); assert.ok(!same('seven', '7s 5s 4s 3s 2s', '7s 5h 4d 3c 2s', 31, HIGH)); assert.ok(!same('seven', 'Kh 7s 5s 4s 3s', 'Kh 7s 5s 4h 3s', 15, HIGH));
  assert.ok(same('badugi', '4s 3h 2d Ks', '4s 3h 2d Kh', 7, LOW)); assert.ok(!same('badugi', '4s 3h 2d Kc', '4s 3h 2s Kc', 7, LOW));
});

for (const game of ['seven', 'single', 'ace-five', 'badugi', 'badeucey', 'badacey']) {
  const file = fileURLToPath(new URL(`../solves/hands/${game}.bin`, import.meta.url));
  test(`${game}: every hand once, and fair shares`, { skip: !existsSync(file) && 'not worked out' }, () => {
    const b = gunzipSync(readFileSync(file)); const end = b.indexOf(10) + 1; const d = JSON.parse(b.subarray(0, end)); const { N, S, K } = d; let at = end; const take = (Kind, n) => { const size = n * Kind.BYTES_PER_ELEMENT; const x = new Kind(b.buffer.slice(b.byteOffset + at, b.byteOffset + at + size)); at += size + (-size & 3); return x; };
    const h = take(Uint8Array, N * S); const n = take(Uint8Array, N); const grp = take(Uint32Array, N); const eq = take(Uint16Array, N * K); const keep = take(Uint8Array, N * K * 5 / 2); if (d.solved) { take(Uint8Array, 3 * N); take(Int16Array, 3 * N); } assert.equal(at, b.length);
    assert.equal(N, S === 4 ? 16432 : 134459); assert.equal(n.reduce((a, x) => a + x, 0), S === 4 ? 270725 : 2598960); assert.equal(new Set(grp).size, d.groups); assert.equal(grp.reduce((a, x) => Math.max(a, x), 0), d.groups - 1);
    // Two who hold any hand share the pot, and whoever draws last gets more of it. Better hands leave less.
    assert.equal(K, 20); assert.ok(Math.abs(d.mean[0] + d.mean[1] - 1) < 2e-4, `${d.mean}`); for (let k = 0; k < K; k += 1) { if (k & 1) assert.ok(d.mean[k] > d.mean[k - 1], `${d.mean}`); if (k % 10 > 1) assert.ok(d.mean[k] < d.mean[k - 2]); if (k > 9) assert.ok(d.mean[k] < d.mean[k - 10]); assert.ok(Math.abs(d.seen[k].reduce((a, x) => a + x, 0) - 1) < 1e-3); }
    const R = d.game === 'seven' || d.game === 'single' || d.game === 'badeucey' ? HIGH : LOW; const find = (t) => { const x = cards(t, R); for (let i = 0; i < N; i += 1) if (x.every((c, j) => h[i * S + j] === c)) return i; return -1; };
    const nuts = { badugi: '4c 3d 2h As', badacey: '5s 4c 3d 2h As', 'ace-five': '5s 4c 3d 2h As' }[game] ?? '7s 5c 4d 3h 2s'; const i = find(nuts) < 0 ? null : find(nuts); let top = 0; for (let j = 0; j < N; j += 1) if (eq[j] > eq[top]) top = j;
    assert.deepEqual([...h.subarray(top * S, top * S + S)].map((c) => R[c >> 2]).join(''), [...cards(nuts, R)].map((c) => R[c >> 2]).join('')); assert.equal(keep[top], (1 << S) - 1); if (i !== null) assert.ok(eq[i] > 0.97 * 65535 || game === 'single');
    for (let j = 0; j < N; j += 97) for (let k = 0; k < K * 5 / 2; k += 1) assert.ok(keep[k * N + j] < 1 << S);
  });
}
