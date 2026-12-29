/** Serves the trainer on this machine: node trainer/server.js. The page does all the work. */
import { createServer } from 'node:http';
import { createReadStream, existsSync, readdirSync, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const BOOK = process.env.BOOK || `${root}solves/book`; // late rounds as formulas: gpu/fitted.cpp
const LATE = process.env.LATE || `${root}solves/late`; // late spots solved in full: gpu/keep-all.sh. Used once a file called `ready` is there too. A-5's are in the same place with -ace after it
const PORT = Number(process.env.PORT) || 5280;
const PAGES = { '/': 'index.html', '/hands': 'hands.html', '/engine.js': 'engine.js', '/river.js': 'river.js', '/draw.js': 'draw.js', '/badugi.js': 'badugi.js', '/split.js': 'split.js', '/three.js': 'three.js', '/cell.js': 'cell.js', '/crew.js': 'crew.js', '/suits.js': 'suits.js', '/book.js': 'book.js', '/kept.js': 'kept.js', '/ranks.js': 'ranks.js', '/turn.js': 'turn.js', '/worker.js': 'worker.js', '/plan.js': 'plan.js', '/replay.js': 'replay.js', '/lock.js': 'lock.js', '/ui.css': 'ui.css', '/ui.js': 'ui.js' };
const TYPES = { html: 'text/html; charset=utf-8', css: 'text/css; charset=utf-8', js: 'text/javascript', json: 'application/json', bin: 'application/octet-stream' };

createServer((q, s) => {
  const url = q.url.split('?')[0];
  const data = /^\/data\/((?:(?:(?:three-)?(?:badugi|seven|ace-five|badeucey|badacey)|book|hands)\/)?[\w-]+\.(?:bin|json))$/.exec(url);
  const file = Object.hasOwn(PAGES, url) ? `${root}trainer/${PAGES[url]}` : data ? data[1].startsWith('book/') ? `${BOOK}/${data[1].slice(5)}` : `${root}solves/${data[1].includes('/') ? '' : 'web/'}${data[1]}` : null;
  const [, ace, spot] = /^\/data\/late(-ace)?\/(index\.json|\d+\.bin)$/.exec(url) ?? []; const from = `${LATE}${ace ?? ''}`;
  if (spot && (process.env.LATE || existsSync(`${from}/ready`))) {
    if (spot === 'index.json') { s.writeHead(200, { 'content-type': TYPES.json, 'cache-control': 'no-cache' }); s.end(JSON.stringify(readdirSync(from).filter((f) => f.endsWith('.gz')).map((f) => Number(f.slice(0, -3))))); return; }
    const f = `${from}/${spot.slice(0, -4)}.gz`; if (existsSync(f)) { s.writeHead(200, { 'content-type': TYPES.bin, 'content-encoding': 'gzip', 'content-length': statSync(f).size, 'cache-control': 'max-age=3600' }); createReadStream(f).pipe(s); return; }
  }
  let size = 0;
  try { if (file) size = statSync(file).size; } catch { /* not made yet: node trainer/pack.js */ }
  if (!size) { s.writeHead(404); s.end('Not found'); return; }
  s.writeHead(200, { 'content-type': TYPES[file.split('.').pop()], 'content-length': size, 'cache-control': 'no-cache' });
  createReadStream(file).pipe(s);
}).listen(PORT, '127.0.0.1', () => console.log(`Trainer ready at http://localhost:${PORT}`));
