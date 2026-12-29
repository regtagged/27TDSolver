/** Runs the trainer's engine beside the page: loads the solve, deals, grades. */
import { Folded, Solve, Deal, POST, drills } from './engine.js';
import { Badugi } from './badugi.js';
import { Book } from './book.js';
import { Split } from './split.js';
import { Deal3, Three } from './three.js';
import { by, hire, listen, role } from './crew.js';
import { device, prepare } from './turn.js';
import { fits, keyFrom, unseal } from './lock.js';

const { max, min } = Math;
// Any game but heads-up 2-7: ace-five, badugi, badeucey, badacey, or one of the five three-handed, three-seven say.
const GAME = self.location?.search.slice(1) ?? ''; const THREE = GAME.startsWith('three'); const DATA = GAME ? `data/${GAME}` : 'data';
// Badeucey and badacey.
const SPLIT = /bad(eu|a)cey$/.test(GAME);
// A second one of these solves in full what the first plays from the book, while the player thinks.
const DEEP = role === 'deep';
// A phone closes a page that takes much memory. The solves on the graphics card want over half a gigabyte, so there the bets after the second
// draw come from the stored solve, the last draw is solved smaller, without the card, and nothing is solved ahead.
const PHONE = self.name === 'phone';
let ready = null;
let d = null;
let key = null;
class Offline extends Error {}

async function get(url, options) {
  let r;
  try { r = await fetch(url, options); } catch { throw new Offline(); }
  if (!r.ok) throw new Offline();
  return r;
}

const manifest = async () => (await get(`${DATA}/manifest.json`, { cache: 'no-cache' })).json();

/** Tries a key kept from last time, or a passphrase. Nothing big downloads until one fits. */
async function open({ saved, pass }) {
  told = await manifest(); const { lock } = told;
  if (!lock) return { open: true };
  const k = pass ? await keyFrom(pass, lock.salt) : saved;
  if (!k || !await fits(lock, k)) return { open: false };
  key = k;
  return { open: true, key };
}

let m = null; let told = null; // the manifest, and the same as open() has just read it
let store = null;
const zipped = () => !!m.parts; // packed as 2-7 is: a file for each first draw, zipped
// The trainer on this computer reads its files where they are. Only a site keeps a copy in the browser.
const HOME = /^(localhost|127\.0\.0\.1)$/.test(self.location?.hostname ?? '');
const SITE = !!self.location && !HOME;
const flying = new Map(); // by part: a download on its way. early: nobody waits for it yet
/** Somebody now waits for part i: what was only a guess, and is another part, makes way. */
function wanted(i, tell) { for (const [k, x] of flying) if (k !== i && x.early) x.stop.abort(); const x = flying.get(i); if (x) { x.early = false; x.tell = tell; tell(x.got, m.parts[i].size); } return x; }
function download(i, tell, early) {
  const there = early ? flying.get(i) : wanted(i, tell); if (there) return there.work;
  const { file, size } = m.parts[i]; const url = `${DATA}/${file}`; const x = { got: 0, early, tell, stop: new AbortController() };
  x.work = (async () => {
    const bits = [];
    try {
      const reader = (await get(url, { signal: x.stop.signal, priority: early ? 'low' : 'auto' })).body.getReader();
      for (;;) { const { done, value } = await reader.read(); if (done) break; bits.push(value); x.got += value.length; x.tell(x.got, size); }
    } catch { throw new Offline(); }
    const zipped = new Blob(bits); if (zipped.size !== size) throw new Offline();
    await store?.put(url, new Response(zipped)).catch(() => { /* no room: download again next time */ }); return zipped;
  })().finally(() => flying.delete(i)); flying.set(i, x); return x.work;
}

/** One part, unlocked and unzipped: downloaded, or as it was kept last time. early: only in case it is needed. */
async function part(i, tell, early = false) {
  const { file, size, raw } = m.parts[i]; const url = `${DATA}/${file}`;
  let zipped = await store?.match(url).then((r) => r?.blob());
  if (zipped?.size !== size) zipped = await download(i, tell, early);
  try {
    if (m.lock) zipped = new Blob([await unseal(key, new Uint8Array(await zipped.arrayBuffer()))]);
    // The first part is read all through, so it is not folded.
    if (!i) { const flat = new Uint8Array(await new Response(zipped.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()); if (flat.length !== raw) throw new Error('part of the solve is damaged'); return flat; }
    const out = new Folded(raw); const reader = zipped.stream().pipeThrough(new DecompressionStream('gzip')).getReader();
    let since = performance.now();
    for (;;) { const { done, value } = await reader.read(); if (done) break; out.add(value); if (early && performance.now() - since > 12) { await new Promise((ok) => { setTimeout(ok, 0); }); since = performance.now(); } } // a play made meanwhile goes first
    return out.done();
  } catch (e) {
    if (e instanceof RangeError) throw e;
    await store?.delete(url).catch(() => { /* it is only a copy */ }); throw new Offline(); // damaged: download it again next time
  }
}

/** The other games' files are big and come from this computer, so they are not zipped or kept twice. */
async function whole(name, tell) {
  const r = await get(`${DATA}/${name}`, { cache: 'no-cache' }); const size = Number(r.headers.get('content-length')); const out = new Uint8Array(size); const reader = r.body.getReader(); let got = 0; let told = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; out.set(value, got); got += value.length; if (got - told > 5e6) { told = got; tell(got, size); } }
  if (got !== size) throw new Offline(); return out;
}

/** Late solves need many different hands to learn from, so on this computer they are dealt for longer where few fit the bets. The saved spots have their own setting. */
const varied = (solve) => { if (HOME && !solve.book) { solve.pools = 400; solve.patience = 1500; } return solve; };

async function load() {
  m = told ?? await manifest(); told = null; if (THREE) return new Three[GAME.slice(6)](await (await get(`${DATA}/tree.json`, { cache: 'no-cache' })).json(), await whole('early.bin', (got, size) => postMessage({ got, size })));
  if (!zipped()) return new (SPLIT ? Split : Badugi)(await whole('early.bin', (got, size) => postMessage({ got, size })));
  // Kept between visits where the browser allows it, so nothing downloads twice.
  const kept = GAME || 'td27'; store = self.caches && !HOME ? await caches.open(`${kept}-${m.id}`).catch(() => null) : null;
  if (HOME && self.caches) { for (const k of await caches.keys().catch(() => [])) if (k.startsWith(`${kept}-`)) caches.delete(k); }
  if (store) for (const k of await caches.keys()) if (k.startsWith(`${kept}-`) && k !== `${kept}-${m.id}`) caches.delete(k);
  const all = await part(0, (got, size) => postMessage({ got, size }));
  if (SPLIT) return new Split(m.suits ? (await import('./suits.js')).restore(all) : all); if (GAME === 'badugi') return new Badugi(all);
  const solve = new Solve(all.slice(0, m.abs), all.slice(m.abs));
  // The late rounds as formulas that know the discards. The second worker needs only how the bets before the last draw go.
  const book = GAME || SITE ? null : await get('data/book/book.json', { cache: 'no-cache' }).then((r) => r.json()).catch(() => null); // there or not: without it those rounds are solved as they come
  if (book) solve.book = new Book(solve, await Promise.all(book.rounds.filter((x) => !DEEP || x.stage === 4).map(async (x) => { const [play, worth] = await Promise.all([x.play, ...(DEEP ? [] : [x.worth])].map((name) => whole(`book/${name}`, () => {}))); return [play.buffer, worth?.buffer]; })));
  // Or as spots solved in full beforehand (gpu/keep.mjs), of which each is fetched when a hand comes to it. That is waited for: it takes a few ms from this computer. The others are solved as they come.
  const LATE = { '': 'late', 'ace-five': 'late-ace' }[GAME]; const late = !LATE || book || !HOME ? null : await get(`data/${LATE}/index.json`, { cache: 'no-cache' }).then((r) => r.json()).catch(() => null);
  if (late) { const has = new Set(late); const { Kept } = await import('./kept.js'); solve.book = new Kept(solve, (id) => { if (!has.has(id)) return null; const x = new XMLHttpRequest(); x.open('GET', new URL(`data/${LATE}/${id}.bin`, import.meta.url), false); x.responseType = 'arraybuffer'; try { x.send(); } catch { return null; } return x.status === 200 ? new Uint8Array(x.response) : null; }); solve.book.few = 16000; solve.pools = 400; solve.patience = 1500; }
  return solve;
}

// The games in memory, latest last. One takes 15 to 40 MB, so only a few stay.
const HELD = PHONE ? 2 : GAME ? 4 : 6; const coming = new Map(); // being loaded early, by foresee
const piece = (got, size) => postMessage({ got, size, piece: true });
async function fetchGame(solve, g, early) { const tell = early ? () => {} : piece; solve.addGame(g, await (!zipped() ? whole(`g${String(g).padStart(THREE ? 3 : 2, '0')}.bin`, tell) : part(1 + g, tell, early))); }
/** The game this hand comes to if the player goes on as the solve would, or null: the other side's cards say what it does. */
function next() {
  const x = Deal.unpack(d.v, structuredClone(d.pack())); for (let i = 0; i < 20 && !x.over && x.s.stage < 2; i += 1) { const o = x.options().reduce((p, q) => (q.freq > p.freq ? q : p)); x.apply(o.a, o.keep); x.advance(); }
  return x.s.stage === 2 ? d.v.game(x.s) : null;
}
/** Up to the first draw: loads that one while the player thinks. A phone has room for few, so there it is only downloaded. It drops nothing to make room, as a play may be using it: the next bring does. One that fails is fetched when it is needed. */
function foresee(solve) {
  if (THREE || DEEP || !(HOME || SITE) || !zipped()) return; const of = d;
  setTimeout(async () => {
    if (d !== of || acting || d.over || d.s.stage > 1) return; const g = next(); if (g === null || solve.games.has(g) || coming.has(g)) return;
    if (PHONE) { if (store && !await store.match(`${DATA}/${m.parts[1 + g].file}`)) download(1 + g, () => {}, true).catch(() => {}); return; }
    coming.set(g, fetchGame(solve, g, true).catch(() => {}).finally(() => coming.delete(g)));
  }, 0);
}
/** Sees that all of `games` are in memory, dropping only others to make room. */
async function bring(solve, games) {
  await Promise.all(games.map(async (g) => { if (coming.has(g)) { if (flying.has(1 + g)) wanted(1 + g, piece); await coming.get(g); } if (!solve.games.has(g)) await fetchGame(solve, g); }));
  for (const g of games) { const t = solve.games.get(g); solve.games.delete(g); solve.games.set(g, t); }
  for (const g of solve.games.keys()) { if (solve.games.size <= HELD) break; if (!games.includes(g)) solve.games.delete(g); }
}
// The last draw is solved during the hand, shared among the cores there are.
let crew = null;
/** Deals out the nine rounds by size, and returns what asks whoever holds each. Null to do it all here. */
function pool(cells) {
  // Nine rounds, so up to nine cores, but no more than a third of a big computer.
  const all = navigator.hardwareConcurrency || 1; const size = min(PHONE ? 2 : 9, max(min(PHONE ? 2 : 4, all - 1), Math.floor(all / 3))); if (size < 2 || !self.Worker) return null;
  crew ??= Array.from({ length: size }, () => hire('./cell.js', 'cell'));
  const load = crew.map(() => 0); const who = []; const cost = cells.map((c) => c.sets[0].n + c.sets[1].n);
  for (const i of cells.map((_, k) => k).sort((a, b) => cost[b] - cost[a])) { const w = load.indexOf(min(...load)); who[i] = w; load[w] += cost[i]; }
  crew.forEach((w, k) => w.postMessage({ hold: cells.map((c, i) => [i, c]).filter(([i]) => who[i] === k) }));
  return async (jobs) => {
    const out = [];
    await Promise.all(crew.map((w, k) => { const mine = jobs.map((j, i) => i).filter((i) => who[jobs[i].cell] === k); return mine.length ? new Promise((ok, no) => {
      w.onmessage = ({ data }) => { mine.forEach((i, n) => { out[i] = data[n]; }); ok(); }; w.onerror = w.onmessageerror = () => { by.page = true; no(new Error('a core stopped')); }; w.postMessage({ jobs: mine.map((i) => jobs[i]) });
    }) : null; }));
    return out;
  };
}

// The graphics card, where there is one that will do. It also solves the bets before the last draw.
let card; let finding = null;
async function graphics() {
  if (PHONE) return null;
  if (card === undefined) await (finding ??= device().then((x) => { card = x; card?.lost.then(() => { card = null; }); }));
  return card;
}

/** Solves what is about to start. If that fails, on a small phone say, the hand goes on with the stored strategy. */
async function onTheSpot(stage) {
  postMessage({ busy: stage });
  d.gpu = await graphics();
  if (stage === 4) { try { await d.lastBets(); } catch { d.turn = null; } return; }
  if (stage === 6) { await d.lastRound(); return; }
  try { await d.lastDraw(pool); } catch { d.last = null; for (const w of crew ?? []) w.terminate(); crew = null; }
}

/**
 * The solver plays until it is the player's turn, loading the game they are in when it starts. The player does not wait for the bets
 * after the second draw or the last draw to be solved: where that was not done ahead of them the hand goes on as the solve has them stored,
 * the second worker solves the round in full, and start() takes that over or judges the player's choice by it.
 */
async function advance(solve) { d.gpu = await graphics(); d.aside = !!second(); for (d.advance(); d.wants !== null || d.due; d.advance()) if (d.due) { if (!second()) await onTheSpot(d.due); else { if (d.due === 6) river = { fork: hand().fork(), of: hand(), ready: false }; d.hasty = d.due; } } else await bring(solve, [d.wants]); }

// The second worker, and which round of which hand it is on or has done.
let deep; let sent = 0; const asks = new Map(); let rounds = 0; let study = null;
function second() {
  if (deep !== undefined || DEEP || PHONE || !self.Worker) return deep ?? null;
  let heard = false; deep = hire(`./worker.js${self.location.search}`, 'deep');
  const lost = () => { for (const no of asks.values()) no(null); asks.clear(); study = null; deep = null; if (!heard && !by.page) { by.page = true; deep = undefined; second(); } };
  deep.onmessage = ({ data }) => { heard = true; if (data.hire) { postMessage(data, [data.port]); return; } if (data.first) { first(data); return; } if (data.n === undefined) return; const ok = asks.get(data.n); asks.delete(data.n); ok?.(data.error ? null : data.value); }; deep.onerror = lost; if (key) tell('key', { key }); return deep;
}
function tell(name, body) { if (!deep) return Promise.resolve(null); return new Promise((ok) => { sent += 1; asks.set(sent, ok); deep.postMessage({ n: sent, name, body }); }); }
let acting = false;
// The last bets, played as stored until the second worker has solved them. river: the hand they began in, and that hand's fork being solved.
let river = null; const hand = () => d.now ?? d;
/** Starts on that once the player has the cards in front of them. */
function last() {
  const mine = river; if (!mine || mine.work || mine.of !== hand()) return; const { fork } = mine;
  rounds += 1; mine.id = rounds; mine.work = tell('bets', { id: mine.id, hand: fork.pack() }).then((x) => { if (x) Object.assign(fork, x); mine.ready = !!fork.river; if (!acting) resume(); }).catch(() => {}).then(() => { mine.over = true; });
}
/** Goes on from it, once it is there. */
function resume() { if (!river || !(river.ready || river.first) || river.of !== hand() || d.over || d.solved && !d.early || d.s.stage !== 6) return; hand().resume(river.fork); river.first = false; if (river.ready) river = null; }
/** The second worker has play worth going on from, though it is not done yet. */
function first({ first: id, found, fork, hand: x }) { if (x) { const g = guess.find((y) => y.id === id) ?? (claimed?.id === id ? claimed : null); if (g) { g.first = x; g.came?.(); g.next(); } } else if (study?.id === id) { study.found = found; begin(); } else if (river?.id === id) { Object.assign(river.fork, fork); river.first = true; if (!acting) resume(); } }
function begin() { if (!study?.found || acting || d.mark !== study.mark || d.over || d.solved) return; d.adopt(study.found); study.found = null; ready?.then((solve) => { if (!acting && !guess.length) ahead(solve); }); }
/** Has the round the player is in solved in full, if it was not and is one worth it. So is one that was solved ahead, but cut short. */
function start(solve) {
  if (!d.mark || d.over || d.solved && !d.early || !second()) return; if (study?.mark === d.mark) { begin(); if (study.ready && !study.lent && !solve.book?.whole) study.lent = lend(solve, study); return; } rounds += 1; const mine = { id: rounds, mark: d.mark, ready: false }; study = mine;
  mine.work = tell('study', { id: mine.id, mark: d.mark, have: !!d.solved }).then((ok) => { mine.ready = !!ok; mine.over = true; if (solve.book?.whole || study !== mine || d.mark !== mine.mark || d.over || acting) return; if (ok) mine.lent = lend(solve, mine); else if (!guess.length) ahead(solve); });
}
/** Goes on from that, now that it is there before the player has chosen. */
async function lend(solve, mine) { const x = await tell('lend', { id: mine.id }); if (acting && !mine.wait) { mine.lent = null; return; } if (x && d.mark === mine.mark && !d.over) { d.adopt(x); if (!acting && !guess.length) ahead(solve); } }
/** What comes of p, or undefined if that takes longer than ms: the second worker may be in the middle of something else. */
const soon = (p, ms) => Promise.race([Promise.resolve(p).catch(() => undefined), new Promise((ok) => { setTimeout(ok, ms); })]);
/** The full solve's review of a play, or null. steps: what was done in the round before it. */
const judge = (mine, body) => tell('judge', { id: mine.id, ...body });

/** Whether a play in this round is to be judged by a full solve that is still to come or was not lent. */
const brief = () => (!d.solved || !!d.early) && (d.s.stage === 6 ? !!river && river.of === hand() && !river.over : !!study && study.mark === d.mark && !(study.over && !study.ready));

const view = () => ({
  seat: d.me,
  stage: d.s.stage,
  cards: [...d.hands[d.me]],
  // What the opponent threw and caught stays hidden until the hand is over.
  log: d.log.map((e) => (e.seat === d.me || d.over || e.draw === undefined ? e : { ...e, thrown: [], got: [] })),
  ...d.facing(),
  over: d.over,
  // With three dealt in: whose cards those are, once there is one other left.
  ...(THREE ? { versus: d.versus } : {}),
  theirs: !d.over ? null : !THREE ? [...d.hands[1 - d.me]] : d.versus >= 0 ? [...d.hands[d.versus]] : null,
  options: d.over ? [] : d.options().map(({ a, label }) => ({ a, label })),
});

// Solving ahead: while the player thinks, the second worker plays on from here as if they did what the solve does most, and solves
// the round that follows; then the same for the next likeliest choice. If they do one of those, the hand goes on as it left it, solved
// for longer than there is time for while they wait. If not,
// it stops and lets go of the card before anything else is solved.
const PATIENCE = 600; // ms the player waits for that at most
let guess = []; let claimed = null; let guesses = 0; let warm = null; // claimed: the one the player has gone on with, which may still be on its way
function ahead(solve) {
  guess = []; if (!card || solve.book?.whole || !second()) return; if (!warm) { warm = { ready: false }; tell('warm', {}).then((ok) => { warm.ready = !!ok; }); }
  if (card.slow) return; // it has enough to do with the round the player is in
  // Where the round the player is in has not been solved at all, that comes first.
  if (!warm.ready || d.over || d.s.stage < 3 || d.s.stage > 5 || d.mark && !d.solved) return; const { stage } = d.s; const mine = []; guess = mine; const hand = d.pack();
  const likely = d.options().filter((o) => (stage & 1 ? o.freq > 0 : o.a)).sort((x, y) => y.freq - x.freq); if (stage & 1 && likely.length === 1) likely.push(...d.options().filter((o) => o.a === (likely[0].a === 1 ? 2 : 1)));
  // The second one starts as soon as there is something for the first, if it is a play they may well make.
  const next = (i) => { const o = likely[i]; if (guess !== mine || mine.length !== i || !o || i > 1) return; guesses += 1; const x = { a: o.a, keep: stage & 1 ? o.keep : null, id: guesses, done: false, next: () => { if (likely[i + 1]?.freq >= 0.1) next(i + 1); } }; mine.push(x); x.work = tell('ahead', { id: guesses, game: GAME, hand, a: o.a, keep: o.keep }).then((y) => { x.done = true; next(i + 1); return y; }); }; next(0);
}
/** The hand carried on with a, if that was a guess and led to something solved in time. Otherwise null. */
async function claim(solve, a, keep) {
  const all = guess; guess = []; const g = all.find((x) => x.a === a && (x.keep === null || x.keep === keep)); claimed = g ?? null; const now = all.at(-1); if (now && now !== g && !now.done) { guesses += 1; const free = tell('drop', { id: guesses }); if (!g && d) d.clear = free; } if (!g) return null;
  // What it has so far will do, if that is worth playing from.
  // Nearly every late spot saved: the one to come has its full solve on disk, so there is nothing to wait for.
  const saved = !!solve.book && !solve.book.whole;
  if (!g.done && !g.first && !saved) { postMessage({ busy: min(6, d.s.stage + 1) }); tell('hurry', { id: g.id }); await Promise.race([g.work, new Promise((ok) => { g.came = ok; setTimeout(ok, PATIENCE); })]); }
  if (g.first && !(g.done && await g.work)) { guesses += 1; const free = tell('drop', { id: guesses }); const on = (THREE ? Deal3 : Deal).unpack(solve, g.first); (on.now ?? on).clear = free; return on; }
  if (!g.done) { guesses += 1; d.clear = tell('drop', { id: guesses }); return null; } const x = await g.work; return x && (THREE ? Deal3 : Deal).unpack(solve, x);
}

/** The full review of a play, once it is there. */
function send(id, full) { full.catch(() => null).then((review) => postMessage({ late: id, review })); }
// The review of a play already made, while the solve's next piece is still to come. If that
// download fails, acting again picks up from there instead of playing twice.
let owed = null; let late = 0; let owing = null; // owing: a review to ask for once the hand has what it needs itself
/** Pricing odd cards thrown at the first draw takes up to five more pieces. On a site the hand does not wait for those: this is what to ask the second worker for after it, or null. */
async function dear(solve, a, keep) {
  if (!SITE || !zipped() || d.s.stage !== 1 || !second()) return null; const on = d.me ? solve.game({ ...d.s, d1: min(d.s.bb, 4) * 5 + min(a, 4) }) : -1; // on: the piece the hand goes on in anyway
  let away = 0; for (const g of d.needs(a, keep)) if (g !== on && !solve.games.has(g) && !coming.has(g) && !await store?.match(`${DATA}/${m.parts[1 + g].file}`)) away += 1;
  return away ? structuredClone(d.pack()) : null;
}
/** The review of such a play until then. */
function unpriced(a, keep) { const opts = d.options().map((o) => ({ ...o, ev: 0 })); let chosen = opts.findIndex((o) => o.a === a); if (d.odd(a, keep)) { opts.push({ ...opts[chosen], keep, freq: null, label: `${opts[chosen].label}, your cards`, own: true }); chosen = opts.length - 1; } return { opts, chosen, best: chosen, ref: chosen, loss: 0, se: 0, wrongCards: false, thin: true, quick: true }; }

const api = {
  // hands: which to deal, as drills() has it. Hands are dealt again for the seat the first one had, so that the filter does not favour a seat.
  async new({ seat, hands }, solve) {
    owed = null; await claim(solve, -1); if (card?.slow && river?.id) tell('leave', { id: river.id });
    // A button that folds first leaves the big blind nothing to do, so deal again.
    const next = (at) => { do d = THREE ? new Deal3(solve, at ?? (Math.random() * 3) | 0).advance() : new Deal(solve, at === 0 || at === 1 ? at : Math.random() < 0.5 ? 0 : 1).advance(); while (d.over); };
    next(seat); for (const { me } = d; !drills(d, hands);) next(me);
    d.deep = true; await graphics(); start(solve); ahead(solve); last(); foresee(solve);
    return view();
  },
  // With `stop` set, a blunder is priced but not played: the page asks what to do.
  async act({ a, keep, stop, line, force }, solve) {
    acting = true; const at = study; if (at?.lent) { at.wait = true; await soon(at.lent, 150); at.wait = false; } resume();
    try { return await this.go({ a, keep, stop, line, force }, solve); } finally { acting = false; }
  },
  async go({ a, keep, stop, line, force }, solve) {
    let review = owed?.review ?? null;
    if (!owed && !force) {
      let full = null; const { pot, owe, paid } = d.facing(); const slow = await dear(solve, a, keep);
      // The piece this hand is in comes first: pricing an odd first draw brings in many, and letting go of them must not take that one.
      await bring(solve, [...new Set([...(d.s.stage > 1 && d.s.stage < 7 ? [solve.game(d.s)] : []), ...(slow ? [] : d.needs(a, keep))])]);
      // `paid` is what I have put in so far, so EVs can be shown from here on, with a fold worth 0.
      review = { paid: paid ?? (pot - (owe || 0)) / 2, stage: d.s.stage, cards: [...d.hands[d.me]], ...(slow ? unpriced(a, keep) : brief() ? { ...d.grade(a, keep, line, 20000), quick: true } : d.grade(a, keep, line)) };
      if (slow) { late += 1; review.late = late; const { paid: p, stage, cards } = review; owing = { id: late, ask: () => tell('price', { hand: slow, a, keep, line }).then((x) => x && { paid: p, stage, cards, thin: false, ...x }) }; }
      if (review.quick && study && study.mark === d.mark && !(study.over && !study.ready)) {
        const mine = study; const body = { a, keep, line, steps: d.path.slice(d.mark.path.length).map((e) => ({ seat: e.seat, a: e.a })) }; const { paid: p, stage, cards } = review; full = judge(mine, body).then((x) => x && { paid: p, stage, cards, ...x });
        const done = mine.ready ? await soon(full, 250) : undefined; if (done) review = done; else { late += 1; const id = late; review.late = id; send(id, full); }
      }
      if (river && river.of === hand() && d.s.stage === 6 && (!d.solved || d.early) && !river.over) {
        const mine = river; const at = hand(); const { left, reach } = at; const steps = at.path.slice(mine.fork.path.length).map((e) => ({ seat: e.seat, a: e.a })); const { paid: p, stage, cards } = review; late += 1; const id = late; review.quick = true; review.late = id; mine.wanted = true;
        full = mine.work.then(() => (mine.ready ? { paid: p, stage, cards, ...mine.fork.after({ left, reach }, steps).grade(a, keep, line) } : null)); send(id, full);
      }
      // A quick grade does not stop the player by itself: the full one is given a moment to say so too, and otherwise tells them afterwards.
      if (stop && review.late && (review.clear ?? review.loss) >= line) { const x = await soon(full, 800); if (x) review = x; }
      if (stop && !review.late && !review.rough && (review.clear ?? review.loss) >= line) return { review, held: true, ...view() };
    }
    if (!owed) { const on = await claim(solve, a, keep); if (on) d = on; else d.apply(a, keep); owed = { review };}
    await advance(solve); owed = null; if (owing) { send(owing.id, owing.ask()); owing = null; } if (study && !study.over && (d.over || d.mark !== study.mark)) tell('leave', { id: study.id }); start(solve); ahead(solve); last(); foresee(solve);
    return { review, held: false, ...view() };
  },
};

// What the second worker is asked. Only the latest rounds are kept, and one that is out of date before it starts is skipped.
const studies = new Map(); const turns = new Map(); // by round on a slow card, where the processor need not wait for what the card is at
let newest = 0; let gone = 0; // gone: the player has left that round
let hurry = 0; let latest = 0; let playing = Promise.resolve(); // solving ahead: the newest hand sent, and the one being worked on
/** Values whose big arrays are handed over, not copied. The solve's own tables must stay here. */
class Gift { constructor(value, solve) { this.value = value; const kept = new Set(); const found = new Set(); const seen = new Set(); const walk = (x, to) => { if (!x || typeof x !== 'object' || seen.has(x)) return; seen.add(x); if (ArrayBuffer.isView(x)) { to.add(x.buffer); return; } for (const y of x instanceof Map ? x.values() : Object.values(x)) walk(y, to); }; walk(solve, kept); walk(value, found); this.buffers = [...found].filter((b) => !kept.has(b) && b.byteLength > 1e5); } }
// Who goes first on the card: 0, small solves somebody may be about to need; 1, the round the player is in, in full; 2, those to come, in full.
const jobs = new Set(); const nap = (ms) => new Promise((ok) => { setTimeout(ok, ms); });
/** Waits while anything more urgent than job is being solved, after giving what the player's side asks next the time to get here. */
async function room(job, fresh = false) { await nap(fresh ? 60 : 0); while (!job.quit() && [...jobs].some((x) => x.level < job.level)) await nap(5); }
/** Runs work(job) as one of those. Once `told` its small solve is over. */
async function queued(level, quit, work) { const job = { level: 0, then: level, quit, fresh: true }; job.told = () => { job.level = job.then; }; job.hold = () => { job.level = job.then; const { fresh } = job; job.fresh = false; return room(job, fresh); }; jobs.add(job); try { return await work(job); } finally { jobs.delete(job); } }
const aside = {
  /** A play at the first draw, priced once the pieces that takes are here. */
  async price({ hand: x, a, keep, line }, solve) {
    const f = Deal.unpack(solve, x); const all = f.needs(a, keep);
    // One at a time, so that most of the line is left for what the player waits for.
    for (const g of all) if (!solve.games.has(g) && !await store?.match(`${DATA}/${m.parts[1 + g].file}`)) await download(1 + g, () => {}, true).catch(() => {});
    await bring(solve, all); return f.grade(a, keep, line);
  },
  async warm(_, solve) { const gpu = await graphics(); if (gpu) await prepare(gpu, { tree: POST, split: !!solve.badugi && solve.size === 5, groups: solve.group.reduce((x, y) => max(x, y), 0) + 1 }).catch(() => {}); return !!gpu; },
  async hurry({ id }) { hurry = id; return true; },
  async drop({ id }) { latest = id; await playing; return true; },
  async ahead({ id, game, hand, a, keep }, solve) {
    if (game !== GAME) throw new Error('that hand is of another game');
    latest = id; const before = playing;
    const quit = () => id !== latest || (hurry === id && 'enough');
    const work = queued(2, quit, async (job) => {
      await before; if (id !== latest) return null;
      d = (THREE ? Deal3 : Deal).unpack(solve, hand); await bring(solve, [...new Set([solve.game(d.s), ...d.needs(a, keep)])]); d.apply(a, keep); d.gpu = await graphics(); d.quit = quit; d.hold = job.hold; let solved = false;
      for (d.advance(); d.wants !== null || d.due; d.advance()) { if (d.due) { const at = d.due; job.level = 0; job.fresh = true; d.tell = (y) => { job.told(); if (at === 5) (d.now ?? d).last = y; postMessage({ first: id, hand: d.pack() }); }; await onTheSpot(at); d.tell = null; solved = true; } else await bring(solve, [d.wants]); if (id !== latest) return null; }
      return solved ? new Gift(d.pack(), solve) : null;
    }); playing = work.catch(() => null); return work;
  },
  /** The last bets of a hand that has just come to them. */
  async bets({ id, hand: x }, solve) { return queued(0, () => id <= gone && !!card?.slow, async (job) => {
    await playing; const f = Deal.unpack(solve, x); await bring(solve, [solve.game(f.s)]); f.gpu = await graphics();
    // A slow card: play goes on from the processor's answer, and the card's follows, unless there is another hand by then.
    if (f.gpu?.slow) { const g = f.fork(); f.settleFirst(); if (!f.river) return null; job.told(); postMessage({ first: id, fork: f.pack() }); g.gpu = f.gpu; g.quit = job.quit; g.hold = job.hold; await g.lastRound(); return new Gift((g.river ? g : f).pack(), solve); }
    f.tell = () => postMessage({ first: id, fork: f.pack() }); if (f.gpu) await f.lastRound(); if (!f.river) f.settle(); return f.river ? new Gift(f.pack(), solve) : null; }); },
  key({ key: k }) { key = k; },
  study({ id, mark, have }, solve) {
    const quit = () => (id < newest || id <= gone) && (!studies.get(id)?.wanted || 'enough');
    newest = id; const lane = card?.slow ? mark.s.stage : 0; const work = (turns.get(lane) ?? Promise.resolve()).then(() => queued(1, quit, async (job) => { if (id < newest && !studies.get(id)?.wanted) return null; await bring(solve, [solve.game(mark.s)]); const x = Deal.study(solve, mark, await graphics()); x.quit = quit; x.hold = job.hold; x.have = have; if (have) job.told(); x.tell = (y) => { job.told(); postMessage({ first: id, found: x.handed(mark.s.stage === 4 ? { turn: y } : { last: y }) }); }; return await x.work(pool).catch(() => false) ? x : null; })); const turn = work.catch(() => null); turns.set(lane, turn);
    const mine = { work: turn, wanted: 0, over: false }; studies.set(id, mine); turn.then(() => { mine.over = true; });
    // One that a play waits to be judged by stays a while longer: on a slow card it can take that long.
    for (const [k, x] of studies) if (k < id - 3 && (x.over || !x.wanted || !card?.slow || k < id - 12)) studies.delete(k); return turn.then(Boolean);
  },
  /** The player has left that round. To grade a play already made there the solve goes on, but not to the end. */
  async leave({ id }) { gone = max(gone, id); },
  /** What a finished one found, handed over. */
  async lend({ id }, solve) { const x = await studies.get(id)?.work; if (!x) return null; studies.delete(id); return new Gift(x.found, solve); },
  async judge({ id, steps, a, keep, line }) { const it = studies.get(id); if (!it) return null; it.wanted += 1; const x = await it.work; if (!x) return null; x.catchUp(steps); return x.grade(a, keep, line); },
};

onmessage = async ({ data: { n, name, body } }) => {
  try {
    if (name === 'open') { postMessage({ n, value: await open(body) }); return; }
    if (name !== 'key') ready ??= load().then(varied).catch((e) => { ready = null; throw e; });
    const value = await (DEEP ? aside : api)[name](body, name === 'key' ? null : await ready); if (value instanceof Gift) postMessage({ n, value: value.value }, value.buffers); else postMessage({ n, value });
  } catch (e) {
    postMessage({ n, error: e instanceof RangeError ? 'This device does not have enough free memory for the solve. Try a computer.' : e instanceof Offline ? 'The solve could not be downloaded. Check your connection and try again.' : e.message });
  }
};
listen();
