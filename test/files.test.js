/** Every file the page loads is served locally and copied to the public site. One missing stops the whole trainer. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (f) => readFileSync(new URL(`../trainer/${f}`, import.meta.url), 'utf8');

test('the server and the public site have every file the page loads', () => {
  const need = new Set(['index.html']); const todo = ['worker.js', 'cell.js'];
  for (const m of read('index.html').matchAll(/(?:from|import\(|src=|new Worker\()\s*['"`]\.?\/?([\w-]+\.js)/g)) todo.push(m[1]);
  while (todo.length) { const f = todo.pop(); if (need.has(f)) continue; need.add(f); for (const m of read(f).matchAll(/(?:from |import\(|new URL\()\s*['"`]\.\/([\w-]+\.js)/g)) todo.push(m[1]); }
  assert.ok(need.size > 8, [...need].join());
  for (const list of ['server.js', 'publish.js']) for (const f of need) assert.ok(read(list).includes(`'${f}'`), `${list} leaves out ${f}`);
});
