import { test } from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { hashOf, jobs } from '../trainer/unpack.mjs';

const from = fileURLToPath(new URL('../solves-packed', import.meta.url));
const games = existsSync(from) ? readdirSync(from).filter((g) => existsSync(`${from}/${g}/packed.json`)) : [];

const KINDS = ['ace-five', 'badugi', 'three-badugi']; // one of each kind of file; npm run solves checks them all

for (const game of games) test(`${game} is packed whole${KINDS.includes(game) ? ' and unpacks to what was scored' : ''}`, () => {
  const dir = `${from}/${game}`; const { g, sound, job } = jobs(dir); assert.ok(sound, 'head.bin'); assert.equal(g.files.length, g.fives ? 15 : g.wide ? 3 : 10);
  for (const f of readdirSync(dir)) assert.ok(statSync(`${dir}/${f}`).size < 50e6, `${f} is too large for GitHub`);
  if (KINDS.includes(game)) { const k = g.order.at(-1); assert.equal(hashOf(job(k)), g.files[k]); }
});

test('damage does not go unnoticed', { skip: !games.length }, () => {
  const { g, job } = jobs(`${from}/ace-five`); const k = g.order.at(-1); const j = job(k); j.x[j.x.length >> 1] ^= 16; assert.notEqual(hashOf(j), g.files[k]);
});
