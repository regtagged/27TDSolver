/** Every file the pages load is served locally and copied to the public site. One missing stops the whole trainer. */
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const read = (f) => readFileSync(new URL(`../trainer/${f}`, import.meta.url), 'utf8');
/** What a page names itself: scripts, stylesheets and modules. */
const named = (page) => [...read(page).matchAll(/(?:src=|href=|import\(|new Worker\()\s*['"`]\/?(?:\.\/)?([\w-]+\.(?:js|css))/g)].map((m) => m[1]);

test('the server and the public site have every file the trainer loads', () => {
  const need = new Set(['index.html']); const todo = ['worker.js', 'cell.js', ...named('index.html')];
  while (todo.length) { const f = todo.pop(); if (need.has(f)) continue; need.add(f); for (const m of read(f).matchAll(/(?:from |import\(|new URL\()\s*['"`]\.\/([\w-]+\.js)/g)) todo.push(m[1]); }
  assert.ok(need.size > 10 && need.has('ui.css') && need.has('ui.js'), [...need].join());
  for (const list of ['server.js', 'publish.js']) for (const f of need) assert.ok(read(list).includes(`'${f}'`), `${list} leaves out ${f}`);
});

test('the server has every file the rankings page loads', () => {
  const need = named('hands.html'); assert.ok(need.includes('ui.css') && need.includes('ui.js'), need.join());
  for (const f of need) assert.ok(read('server.js').includes(`'${f}'`), `server.js leaves out ${f}`);
});
