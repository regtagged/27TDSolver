import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { createServer } from 'node:http';
import { fileURLToPath } from 'node:url';
import { Deal, Solve } from '../trainer/engine.js';
import { describe, facts } from '../trainer/explain.js';
import { unpack } from '../trainer/pack.js';

const root = fileURLToPath(new URL('..', import.meta.url)); const web = `${root}solves/web`;
const cards = (t) => t.split(' ').map((x) => '23456789TJQKA'.indexOf(x[0]) * 4 + 'shdc'.indexOf(x[1]));
const num = (x) => parseFloat(x) / 100;

test('hands are described the way 2-7 ranks them', () => {
  for (const [h, more, want] of [['2s 3h 4d 5c 7s', false, 'made seven-low'], ['3s 4h 5d 6c 7s', false, 'straight or flush'], ['2s 3h 4d 5c As', false, 'queen-, king- or ace-low'], ['2s 2h 4d 5c 7s', false, 'pair or worse'], ['2s 3s 4s 5s 7s', false, 'straight or flush'], ['2s 3h 4d 7c Ks', true, 'four different cards eight or lower'], ['2s 3h 5d 8c Js', false, 'jack-low']]) assert.equal(describe(cards(h), more), want, h);
});

test('the facts agree with the prices they explain', { skip: !existsSync(`${web}/manifest.json`) }, () => {
  const solve = new Solve(...unpack(web)); let checked = 0; let sample = null;
  for (let i = 0; i < 40; i += 1) {
    const d = new Deal(solve, i & 1).advance();
    while (!d.over) {
      const o = d.options(); const pick = o[Math.floor(Math.random() * o.length)]; const r = d.grade(pick.a, pick.keep, 0.25, 20000); const f = facts(d, r);
      if (f) {
        for (const x of f.options) {
          if (x.option === 'Fold') { assert.equal(Math.abs(x.evFromHereBb), 0); continue; }
          assert.ok(Math.abs(num(x.solverFoldsAtSomePointAfter) + num(x.youFoldLater) + num(x.reachesShowdown) - 1) < 0.02);
          // On a last-round call the price follows from the win rate alone.
          if (d.s.stage === 6 && x.option === 'Call') { const ev = num(x.youWinAtShowdown) * (f.potBb + f.toCallBb) - f.toCallBb; assert.ok(Math.abs(ev - x.evFromHereBb) < 0.25, `${ev} ${x.evFromHereBb}`); checked += 1; if (/worse/.test(x.verdict)) sample = f; }
        }
        assert.ok(JSON.stringify(f).length < 20000);
      }
      const go = d.s.stage & 1 || r.thin ? pick : r.opts.find((x) => x.a === 1) ?? pick; d.apply(go.a, go.keep); d.advance();
    }
  }
  assert.ok(checked > 3); console.log(JSON.stringify(sample, null, 1));
});

test('the local server streams an answer and turns other sites away', async () => {
  let sent = null;
  const fake = createServer(async (q, s) => {
    let b = ''; for await (const x of q) b += x; sent = JSON.parse(b);
    const ev = (type, x) => s.write(`event: ${type}\ndata: ${JSON.stringify({ type, ...x })}\n\n`);
    s.writeHead(200, { 'content-type': 'text/event-stream' });
    ev('message_start', { message: { id: 'm', type: 'message', role: 'assistant', model: sent.model, content: [], stop_reason: null, stop_sequence: null, usage: { input_tokens: 1, output_tokens: 1 } } });
    ev('content_block_start', { index: 0, content_block: { type: 'text', text: '' } });
    for (const text of ['Calling loses ', 'too often.']) ev('content_block_delta', { index: 0, delta: { type: 'text_delta', text } });
    ev('content_block_stop', { index: 0 }); ev('message_delta', { delta: { stop_reason: 'end_turn', stop_sequence: null }, usage: { output_tokens: 5 } }); ev('message_stop', {}); s.end();
  });
  await new Promise((r) => fake.listen(0, '127.0.0.1', r)); const PORT = 5291;
  const child = spawn(process.execPath, [`${root}trainer/server.js`], { env: { ...process.env, PORT, ANTHROPIC_API_KEY: 'test', ANTHROPIC_BASE_URL: `http://127.0.0.1:${fake.address().port}` } });
  try {
    await new Promise((r) => child.stdout.once('data', r));
    const ask = (origin, option) => fetch(`http://localhost:${PORT}/ai`, { method: 'POST', headers: { origin, 'content-type': 'application/json' }, body: JSON.stringify({ option, facts: { options: [{ option: 'Call' }] } }) });
    assert.equal((await ask('https://example.com', 'Call')).status, 403); assert.equal(sent, null);
    const lines = (await (await ask(`http://localhost:${PORT}`, 'Call')).text()).trim().split('\n').map((x) => JSON.parse(x));
    assert.equal(lines.map((x) => x.text ?? '').join(''), 'Calling loses too often.'); assert.deepEqual(lines.at(-1), { done: true });
    assert.equal(sent.model, 'claude-opus-5-6'); assert.match(sent.messages[0].content, /Why is "Call" worse/);
    assert.match(await (await ask(`http://localhost:${PORT}`, 'Dance')).text(), /not part of this decision/);
  } finally { child.kill(); fake.close(); }
});
