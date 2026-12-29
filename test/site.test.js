/** What a site's visitors are sent is made smaller, and has to come out as it was. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { gunzipSync, gzipSync } from 'node:zlib';
import { Folded } from '../trainer/engine.js';
import { Badugi } from '../trainer/badugi.js';
import { restore, shrink } from '../trainer/suits.js';

const at = (x) => fileURLToPath(new URL(`../solves/${x}`, import.meta.url)); const here = (g) => existsSync(at(`${g}/manifest.json`));

for (const g of ['badeucey', 'badacey']) test(`${g}'s first file comes back byte for byte, from under a third of the download`, { skip: !here(g) }, () => {
  const z = readFileSync(at(`${g}/${JSON.parse(readFileSync(at(`${g}/manifest.json`))).parts[0].file}`)); const x = new Uint8Array(gunzipSync(z)); const y = shrink(x);
  assert.ok(Buffer.from(restore(y)).equals(Buffer.from(x))); const n = gzipSync(y, { level: 9 }).length; assert.ok(n * 3 < z.length, `${n} of ${z.length}`);
});

test('badugi plays the same from folded files', { skip: !here('badugi') }, () => {
  const early = new Uint8Array(readFileSync(at('badugi/early.bin'))); const x = new Uint8Array(readFileSync(at('badugi/g04.bin'))); const whole = new Badugi(early); const folded = new Badugi(early);
  const f = new Folded(x.length); f.add(x); whole.addGame(4, x); folded.addGame(4, f.done()); assert.ok(f.x.length + f.at.byteLength < x.length / 4);
  const d1 = Array.from({ length: 25 }, (_, i) => i).find((i) => whole.game({ pre: 0, d1: i }) === 4); const r = (n) => Math.floor(Math.random() * n);
  for (let i = 0; i < 50000; i += 1) {
    const stage = 4 + r(3); const s = { stage, pre: 0, d1, r1: r(9), d2: r(16), r2: r(9), d3: r(9), c: 3 + r(3) }; const node = stage & 1 ? r(2) : r(9); const c = r(4 * 1092);
    whole.probs(s, stage, node, c); const p = [...whole.p]; folded.probs(s, stage, node, c); assert.deepEqual([...folded.p], p);
  }
});
