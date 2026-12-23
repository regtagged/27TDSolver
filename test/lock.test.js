import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fits, keyFrom, newSalt, unseal } from '../trainer/lock.js';
import { lockUp } from '../trainer/publish.js';

test('a published solve opens with its passphrase and nothing else', async () => {
  const from = mkdtempSync(join(tmpdir(), 'lock-')); const to = mkdtempSync(join(tmpdir(), 'lock-'));
  try {
    const plain = Buffer.from('pretend this is a solve '.repeat(50));
    writeFileSync(join(from, 'a-00.bin'), plain);
    writeFileSync(join(from, 'manifest.json'), JSON.stringify({ id: 'a', abs: 1, raw: 2, size: plain.length, parts: [{ file: 'a-00.bin', size: plain.length, raw: 2 }] }));
    const salt = newSalt(); await lockUp(from, to, { passphrase: 'maple river otter', salt });
    const m = JSON.parse(readFileSync(join(to, 'manifest.json'))); const sealed = readFileSync(join(to, 'a-00.bin'));
    assert.equal(m.parts[0].size, sealed.length); assert.equal(m.size, sealed.length);
    assert.ok(!sealed.includes('pretend')); assert.ok(!JSON.stringify(m).includes('maple'));

    const key = await keyFrom(' Maple-river  OTTER ', m.lock.salt);
    assert.equal(await fits(m.lock, key), true);
    assert.deepEqual(Buffer.from(await unseal(key, new Uint8Array(sealed))), plain);

    const wrong = await keyFrom('maple river otters', m.lock.salt);
    assert.equal(await fits(m.lock, wrong), false);
    await assert.rejects(unseal(wrong, new Uint8Array(sealed)));
  } finally { rmSync(from, { recursive: true, force: true }); rmSync(to, { recursive: true, force: true }); }
});
