/** The trainer's local server: node trainer/server.js, then open the address it prints. */
import { createServer } from 'node:http';
import { randomUUID } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Solve, Deal } from './engine.js';

const root = fileURLToPath(new URL('..', import.meta.url));
const PORT = Number(process.env.PORT) || 5280;
const HOST = process.env.HOST || '127.0.0.1'; // set HOST to serve other machines
const MOST = 100; // hands kept in play, about 4 MB each
const solve = new Solve(`${root}gpu/abs.bin`, process.env.SOLVE || `${root}solves/heads-up`);
const games = new Map();

const view = (d) => ({
  seat: d.me,
  stage: d.s.stage,
  cards: [...d.hands[d.me]],
  // What the opponent threw and caught stays hidden until the hand is over.
  log: d.log.map((e) => (e.seat === d.me || d.over || e.draw === undefined ? e : { ...e, thrown: [], got: [] })),
  ...d.facing(),
  over: d.over,
  theirs: d.over ? [...d.hands[1 - d.me]] : null,
  options: d.over ? [] : d.options().map(({ a, label }) => ({ a, label })),
});

const api = {
  new({ seat }) {
    let d;
    // A button that folds first leaves the big blind nothing to do, so deal again.
    do d = new Deal(solve, seat === 0 || seat === 1 ? seat : Math.random() < 0.5 ? 0 : 1).advance(); while (d.over);
    const id = randomUUID(); // nobody can guess their way into another player's hand
    games.set(id, d);
    if (games.size > MOST) games.delete(games.keys().next().value);
    return { id, ...view(d) };
  },
  // With `stop` set, a blunder is priced but not played: the page asks what to do.
  act({ id, a, keep, stop, line, force }) {
    const d = games.get(id);
    if (d) { games.delete(id); games.set(id, d); } // the longest idle goes first
    if (!d || d.over) throw new Error('That hand is over. Deal a new one.');
    if (!d.options().some((o) => o.a === a)) throw new Error('That action is not available.');
    if (d.s.stage & 1) {
      let k = 0;
      for (let i = 0; i < 5; i += 1) k += keep >> i & 1;
      if (!Number.isInteger(keep) || keep < 0 || keep > 31 || k !== 5 - a) throw new Error('The cards kept do not match the draw.');
    }
    let review = null;
    if (!force) {
      const limit = line > 0 ? line : 0.25;
      review = { stage: d.s.stage, cards: [...d.hands[d.me]], ...d.grade(a, keep, limit) };
      if (stop && !review.common && review.loss >= limit) return { review, held: true, id, ...view(d) };
    }
    d.apply(a, keep);
    d.advance();
    return { review, held: false, id, ...view(d) };
  },
};

createServer((q, s) => {
  const send = (code, type, body) => { s.writeHead(code, { 'content-type': type, 'cache-control': 'no-store' }); s.end(body); };
  if (q.method === 'GET' && q.url === '/') { send(200, 'text/html; charset=utf-8', readFileSync(`${root}trainer/index.html`)); return; }
  const name = q.url.startsWith('/api/') ? q.url.slice(5) : '';
  if (q.method !== 'POST' || !Object.hasOwn(api, name) || !(q.headers['content-type'] || '').startsWith('application/json')) { send(404, 'text/plain', 'Not found'); return; }
  let body = '';
  q.on('data', (x) => { body += x; if (body.length > 1e4) q.destroy(); });
  q.on('end', () => {
    try { send(200, 'application/json', JSON.stringify(api[name](JSON.parse(body)))); } catch (e) { send(400, 'application/json', JSON.stringify({ error: e.message })); }
  });
}).listen(PORT, HOST, () => console.log(`Trainer ready at http://${HOST === '127.0.0.1' ? 'localhost' : HOST}:${PORT}`));
