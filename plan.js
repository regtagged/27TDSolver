/**
 * The training plan on the trainer's page: goals to be met one by one. The page says what was played; this keeps count.
 *
 * A goal counts graded decisions in its game, made with its settings, in its stages of the hand (0 before the first draw, 1 the first draw, 2 the
 * bets after it, and so on to 6, the last bets). It is met once the last `need` of them gave up no more than `target` big blinds each, and there
 * is a note on each of the costliest few. Targets come from what a player who misjudges every option by about 0.2 bb gives up there: 0.025
 * on the button before the draw, 0.05 in the big blind, 0.06 when drawing, 0.025 betting after the first two draws; on the last bets under 0.01.
 */
{
  const GOALS = [
    { id: 'open', title: 'Starting hands on the button', why: 'Raise or fold. Say which before you look at the buttons. To go faster, press New hand after your first decision.', game: '', seat: '1', hands: 'close', line: '0.1', stages: [0], need: 100, target: 0.02 },
    { id: 'defend', title: 'Starting hands in the big blind', why: 'Call, raise again or fold against a raise. To go faster, press New hand after your first decision.', game: '', seat: '0', hands: 'close', line: '0.1', stages: [0], need: 100, target: 0.04 },
    { id: 'draws', title: 'Stand pat or break', why: 'Before each draw, look at how many the solver drew and how many draws are left. Then choose your cards.', game: '', seat: '', hands: 'vpip', line: '0.1', stages: [1, 3, 5], need: 150, target: 0.05 },
    { id: 'middle', title: 'Betting after a draw', why: 'After the first and second draw. Say what you think the solver holds before you bet, call or fold.', game: '', seat: '', hands: 'vpip', line: '0.1', stages: [2, 4], need: 150, target: 0.025 },
    { id: 'last', title: 'The last bets', why: 'Thin value bets, bluffs after a miss, and calls with middling hands.', game: '', seat: '', hands: 'vpip', line: '0.1', stages: [6], need: 75, target: 0.02 },
    { id: 'discards', title: 'Remember your discards', why: 'Keep the discards hidden and use what you remember: they are the only cards you know are gone. Counts from the first draw on.', game: '', seat: '', hands: 'vpip', line: '0.1', stages: [2, 3, 4, 5, 6], need: 150, target: 0.035, hidden: true },
    { id: 'solid', title: 'Whole hands, solid', why: 'Everything together, from either seat.', game: '', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.05 },
    { id: 'strong', title: 'Whole hands, strong', why: 'The trainer now stops you on much smaller mistakes.', game: '', seat: '', hands: 'close', line: '0.01', need: 1000, target: 0.02 },
    { id: 'badugi', title: 'Badugi', why: 'The same skills with four cards and one of each suit.', game: 'badugi', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
    { id: 'three-seven', title: '2-7, three-handed', why: 'A small blind is in too, so watch both of the others’ draws.', game: 'three-seven', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
    { id: 'three-badugi', title: 'Badugi, three-handed', why: 'Three players in badugi.', game: 'three-badugi', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
    { id: 'elite', title: 'Whole hands, very strong', why: 'About 1,000 hands of heads-up 2-7. Take breaks: tired hands count too.', game: '', seat: '', hands: 'close', line: '0.01', need: 6500, target: 0.01 },
    { id: 'ace-five', title: 'A-5 triple draw', why: 'Aces are low, and straights and flushes do not count.', game: 'ace-five', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
    { id: 'badeucey', title: 'Badeucey', why: 'Half the pot for the best 2-7 hand, half for the best badugi. Aces are high.', game: 'badeucey', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
    { id: 'badacey', title: 'Badacey', why: 'Half the pot for the best A-5 hand, half for the best badugi. Aces are low.', game: 'badacey', seat: '', hands: 'close', line: '0.1', need: 500, target: 0.03 },
  ];
  const WORST = 3; const SMALL = 0.02; // how many mistakes to write a note on, and what is too small to be one
  const tidy = (review) => JSON.parse(JSON.stringify(review, (k, v) => (k === 'late' || k === 'open' || k === 'quick' ? undefined : typeof v === 'number' && !Number.isInteger(v) ? Number(v.toFixed(4)) : v)));
  /** Reads what was saved, whatever state it is in. A run's log: [number, loss] of the latest decisions that count. */
  function read(x) {
    const runs = {}; for (const { id } of GOALS) {
      const r = x?.runs?.[id]; if (!r || !Array.isArray(r.log) || !Array.isArray(r.worst)) continue;
      runs[id] = { log: r.log.filter((y) => Array.isArray(y) && y.every(Number.isFinite) && y.length === 2), count: 0, worst: r.worst.filter((w) => Array.isArray(w?.review?.opts) && Number.isFinite(w.loss)).map((w) => ({ ...w, note: String(w.note ?? '') })), done: r.done?.t ? r.done : null };
      runs[id].count = Math.max(0, Number(r.count) || 0, ...runs[id].log.slice(-1).map((y) => y[0] + 1));
    }
    return { at: GOALS.some((q) => q.id === x?.at) ? x.at : null, runs };
  }
  const run = (state, id) => (state.runs[id] ??= { log: [], count: 0, worst: [], done: null });
  /** Whether a decision counts towards the goal. now: { game, seat, hands, line, stop, shown }, as set when the hand was dealt; stage: of the hand. */
  const fits = (goal, now, stage) => now.game === goal.game && now.seat === goal.seat && now.hands === goal.hands && now.line === goal.line && now.stop && !(goal.hidden && now.shown) && (!goal.stages || goal.stages.includes(stage));
  const short = (x) => Number(x.toFixed(4));
  const blame = (r, k, review) => { if (review.loss >= SMALL) { r.worst.push({ k, loss: short(review.loss), review: tidy(review), note: '' }); r.worst.sort((a, b) => b.loss - a.loss); r.worst.length = Math.min(r.worst.length, WORST); } };
  /** Counts a graded decision. Returns its number, for fix(). */
  function add(r, goal, review) {
    const k = r.count; r.count += 1; r.log.push([k, short(review.loss)]); if (r.log.length > goal.need) r.log.splice(0, r.log.length - goal.need); blame(r, k, review); return k;
  }
  /** Decision k had a quick grade, which the full solve has now put right. */
  function fix(r, k, review) {
    const i = r.log.findIndex((x) => x[0] === k); if (i >= 0) { if (review.rough) r.log.splice(i, 1); else r.log[i][1] = short(review.loss); }
    const note = r.worst.find((x) => x.k === k)?.note; r.worst = r.worst.filter((x) => x.k !== k); if (!review.rough) blame(r, k, review); const w = r.worst.find((x) => x.k === k); if (w && note) w.note = note;
  }
  /** How far a goal is: graded decisions, what they gave up each, and whether the numbers and the notes are there. */
  function progress(goal, r) {
    const n = r.log.length; const lost = n ? r.log.reduce((a, x) => a + x[1], 0) / n : 0; const numbers = n >= goal.need && lost <= goal.target + 1e-9; const notes = r.worst.every((w) => w.note.trim());
    return { n, lost, numbers, notes, met: numbers && notes };
  }
  const next = (state) => GOALS.find((q) => !state.runs[q.id]?.done) ?? null;
  globalThis.PLAN = { GOALS, read, run, fits, add, fix, progress, next };
}
