/** Asks Claude to explain a decision from the solver's own figures. Only the local server uses this. */
export const MODEL = 'claude-opus-5-6';

const SYSTEM = `You explain decisions in heads-up fixed-limit 2-7 triple draw lowball to someone practising against a solver. In this game the best hand is 7-5-4-3-2: aces are high, straights and flushes count against you, and there are three draws. Bets are 1 big blind (bb) up to and including the betting after the first draw, then 2 bb, with a cap of four bets a round.

You get measurements of one decision as JSON, and the option the player is asking about. Explain why that option is worse than the best one.

Where the figures come from: each option was played out thousands of times with the player's exact cards against the hands the solver would really hold after playing this way. "evFromHereBb" counts from this decision, so folding is 0. "youWinAtShowdown" covers only the hands that reach showdown. After this decision the player is assumed to play well.

How to answer:
- Start with the main reason in one plain sentence. Then give the two or three figures that show it, and say what each means for this hand.
- Finish with one short sentence they can use in similar spots. Do not present it as a rule if the figures only support it here.
- Use only figures in the data, or simple arithmetic on them. Do not invent frequencies, ranges or outs. If the data does not show why, say what it does show and that the reason is not clear from it.
- If the gap is under 0.10 bb, say it is small.
- About 80 to 130 words, everyday poker language, short paragraphs, plain text with no headings, bullets or markdown. Write "you" and "the solver". Never mention JSON or field names.`;

/** Calls onText with each piece of the answer. `client` can be replaced in tests. */
export async function explain({ facts, option }, onText, signal, client = null) {
  if (!facts?.options?.some((o) => o.option === option)) throw new Error('That option is not part of this decision.');
  let Anthropic;
  try { ({ default: Anthropic } = await import('@anthropic-ai/sdk')); } catch { throw new Error('The AI package is not installed. Run "npm install" in the project folder, then restart the trainer.'); }
  try {
    const ask = client ?? new Anthropic();
    const stream = ask.beta.messages.stream({
      model: MODEL, max_tokens: 16000, output_config: { effort: 'low' }, system: SYSTEM,
      // If a safety filter wrongly declines, another Claude model answers instead.
      betas: ['server-side-fallback-2026-07-01'], fallbacks: 'default',
      messages: [{ role: 'user', content: `${JSON.stringify(facts)}\n\nWhy is "${option}" worse here?` }],
    }, { signal });
    stream.on('text', onText);
    const m = await stream.finalMessage();
    if (m.stop_reason === 'refusal') throw new Error('Claude declined to answer this one. Try another hand.');
    if (m.stop_reason === 'max_tokens') throw new Error('The answer was cut short. Try again.');
  } catch (e) {
    if (e instanceof Anthropic.AuthenticationError || /authentication|apiKey|api key|credential/i.test(e.message) && !(e instanceof Anthropic.APIError)) throw new Error('Not signed in to the Claude API. See "Ask the AI" in gpu/README.md, then restart the trainer.');
    if (e instanceof Anthropic.RateLimitError) throw new Error('Too many questions at once. Wait a minute and try again.');
    if (e instanceof Anthropic.APIConnectionError) throw new Error('Could not reach Claude. Check your connection and try again.');
    if (e instanceof Anthropic.APIError) throw new Error(/credit balance/i.test(e.message) ? 'Your Claude API account has no credit left. Add some under Billing in the Claude Console.' : `Claude returned an error (${e.status ?? 'unknown'}). Try again.`);
    throw e;
  }
}
