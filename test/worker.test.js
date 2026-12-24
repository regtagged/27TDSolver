/**
 * The worker as a friend's browser runs it: locked files, a connection that drops in the
 * middle of a hand, and a saved copy that has gone bad. Skipped where the solve is not on disk.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { lockUp } from '../trainer/publish.js';
import { newSalt } from '../trainer/lock.js';

const web = fileURLToPath(new URL('../solves/web', import.meta.url));

test('locked files, a dropped connection and a bad saved copy', { skip: !existsSync(`${web}/manifest.json`) }, async () => {
  const dir = mkdtempSync(join(tmpdir(), 'td27-')); const file = (u) => join(dir, u.replace('data/', '')); let rot = false; const rotted = new Set(); let down = false; let fetched = 0; const saved = new Map(); const waiting = new Map(); let n = 0;
  try {
    await lockUp(web, dir, { passphrase: 'correct horse battery staple', salt: newSalt() });
    globalThis.fetch = async (url) => { if (down) throw new TypeError('offline'); fetched += 1; return new Response(readFileSync(file(url))); };
    globalThis.self = globalThis; globalThis.onmessage = null;
    globalThis.caches = { keys: async () => [], delete: async () => true, open: async () => ({ match: async (u) => { if (rot && !rotted.has(u)) { rotted.add(u); const x = readFileSync(file(u)); x[x.length >> 1] ^= 255; saved.set(u, x); } return saved.has(u) ? new Response(saved.get(u)) : undefined; }, put: async (u, r) => { saved.set(u, Buffer.from(await r.arrayBuffer())); }, delete: async (u) => saved.delete(u) }) };
    globalThis.postMessage = (m) => { if (m.n === undefined) return; const [ok, no] = waiting.get(m.n); if (m.error) no(new Error(m.error)); else ok(m.value); };
    await import('../trainer/worker.js');
    const call = (name, body = {}) => new Promise((ok, no) => { n += 1; waiting.set(n, [ok, no]); globalThis.onmessage({ data: { n, name, body } }); });
    assert.equal((await call('open', { pass: 'wrong words' })).open, false); assert.equal((await call('open', { pass: 'correct horse battery staple' })).open, true);

    // The connection drops as the big blind stands pat: the play counts once, and is reviewed.
    let v; do { v = await call('new', { seat: 0 }); v = await call('act', { a: 1, keep: 0, line: 0.25 }); } while (v.over || v.stage !== 1);
    const best = v.options.find((o) => o.a === 0); down = true; const before = v.log.length;
    await assert.rejects(call('act', { a: best.a, keep: 31, line: 0.25 }), /connection/); await assert.rejects(call('act', { a: best.a, keep: 31, line: 0.25 }), /connection/);
    down = false; v = await call('act', { a: best.a, keep: 31, line: 0.25 });
    assert.equal(v.log.slice(before).filter((e) => e.seat === 0 && e.draw !== undefined).length, 1); assert.equal(v.review.stage, 1); assert.ok(v.over || v.stage === 2);

    // From here the first saved copy of each piece is bad: it is dropped, and trying again downloads it.
    rot = true;
    const seen = fetched; let bad = 0; let hands = 0;
    while (hands < 12) {
      v = await call('new', { seat: hands & 1 }); hands += 1;
      for (let i = 0; !v.over && i < 30; i += 1) {
        const o = v.options.filter((x) => x.label !== 'Fold'); const a = v.stage & 1 ? 2 : o[Math.floor(Math.random() * o.length)].a;
        for (let k = 0; ; k += 1) { try { v = await call('act', { a, keep: v.stage & 1 ? 0b10101 : 0, line: 0.25 }); break; } catch (e) { bad += 1; assert.match(e.message, /connection/); assert.ok(k < 8); } }
      }
      assert.ok(v.over);
    }
    assert.ok(bad > 2); assert.ok(fetched - seen >= bad);
    console.log(`${hands} hands after the damage, ${bad} bad copies met, ${fetched - seen} pieces fetched again`);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});
