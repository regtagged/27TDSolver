/** Serves the trainer on this machine: node trainer/server.js. The page does all the work. */
import { createServer } from 'node:http';
import { createReadStream, statSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { explain } from './ai.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const PORT = Number(process.env.PORT) || 5280;
const PAGES = { '/': 'index.html', '/engine.js': 'engine.js', '/worker.js': 'worker.js', '/lock.js': 'lock.js', '/explain.js': 'explain.js' };
const TYPES = { html: 'text/html; charset=utf-8', js: 'text/javascript', json: 'application/json', bin: 'application/octet-stream' };

/** Streams an explanation. Answers cost money, so only this page may ask, not some other site open in the browser. */
async function ask(q, s) {
  const mine = [`localhost:${PORT}`, `127.0.0.1:${PORT}`];
  if (q.method !== 'POST' || !mine.includes(q.headers.host) || !mine.some((h) => q.headers.origin === `http://${h}`)) { s.writeHead(403); s.end('Not allowed'); return; }
  const gone = new AbortController(); s.on('close', () => gone.abort());
  const say = (x) => { if (!s.writableEnded && !s.destroyed) s.write(`${JSON.stringify(x)}\n`); };
  let body = ''; for await (const x of q) { body += x; if (body.length > 30000) { s.writeHead(413); s.end('Too long'); return; } }
  s.writeHead(200, { 'content-type': 'application/x-ndjson', 'cache-control': 'no-store' });
  try { await explain(JSON.parse(body), (text) => say({ text }), gone.signal); say({ done: true }); } catch (e) { if (!gone.signal.aborted) say({ error: e.message }); }
  s.end();
}

createServer((q, s) => {
  const url = q.url.split('?')[0];
  if (url === '/ai') { ask(q, s).catch(() => s.destroy()); return; }
  const data = /^\/data\/([\w-]+\.(?:bin|json))$/.exec(url);
  const file = Object.hasOwn(PAGES, url) ? `${root}trainer/${PAGES[url]}` : data ? `${root}solves/web/${data[1]}` : null;
  let size = 0;
  try { if (file) size = statSync(file).size; } catch { /* not made yet: node trainer/pack.js */ }
  if (!size) { s.writeHead(404); s.end('Not found'); return; }
  s.writeHead(200, { 'content-type': TYPES[file.split('.').pop()], 'content-length': size, 'cache-control': 'no-cache' });
  createReadStream(file).pipe(s);
}).listen(PORT, '127.0.0.1', () => console.log(`Trainer ready at http://localhost:${PORT}`));
