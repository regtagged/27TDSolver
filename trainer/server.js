/** Serves the trainer on this machine: node trainer/server.js. The page does all the work. */
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const BOOK = process.env.BOOK || `${root}solves/book`; // late rounds as formulas: gpu/fitted.cpp
const PORT = Number(process.env.PORT) || 5280;
const PAGES = { '/': 'index.html', '/engine.js': 'engine.js', '/river.js': 'river.js', '/draw.js': 'draw.js', '/badugi.js': 'badugi.js', '/three.js': 'three.js', '/cell.js': 'cell.js', '/book.js': 'book.js', '/ranks.js': 'ranks.js', '/turn.js': 'turn.js', '/worker.js': 'worker.js', '/lock.js': 'lock.js' };
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript', json: 'application/json', bin: 'application/octet-stream' };

createServer((q, s) => {
  const url = q.url.split('?')[0];
  const data = /^\/data\/((?:(?:(?:three-)?(?:badugi|seven)|book)\/)?[\w-]+\.(?:bin|json))$/.exec(url);
  const file = Object.hasOwn(PAGES, url) ? `${root}trainer/${PAGES[url]}` : data ? data[1].startsWith('book/') ? `${BOOK}/${data[1].slice(5)}` : `${root}solves/${data[1].includes('/') ? '' : 'web/'}${data[1]}` : null;
  let size = 0;
  try { if (file) size = statSync(file).size; } catch { /* not made yet: node trainer/pack.js */ }
  if (!size) { s.writeHead(404); s.end('Not found'); return; }
  s.writeHead(200, { 'content-type': TYPES[file.split('.').pop()], 'content-length': size, 'cache-control': 'no-cache' });
  createReadStream(file).pipe(s);
}).listen(PORT, '127.0.0.1', () => console.log(`Trainer ready at http://localhost:${PORT}`));
