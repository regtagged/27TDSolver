/** Shared by the viewer pages: the colours of actions, and the row of seats that leads from decision to decision. */
{
  // Colour goes by the kind of action: "raise 2.5x" and "raise 3x" are one thing at two sizes.
  const OF = { fold: 'fold', check: 'fold', call: 'call', raise: 'raise', bet: 'raise', threebet: 'threebet', allin: 'allin' };
  const colour = (action) => `var(--a-${OF[action?.kind] ?? 'raise'})`;
  const swatch = (action) => `<i class="swatch" style="--of:${colour(action)}"></i>`;
  const bar = (actions, mix) => `<span class="bar" aria-hidden="true">${actions.map((a, i) => `<i style="width:${(mix[i] * 100).toFixed(2)}%;--of:${colour(a)}"></i>`).join('')}</span>`;
  /**
   * Every seat shows the whole of its own decision: the action it took in this line is marked, and the others are still links, so a hand can be
   * walked back and sent down the other road. A seat not yet in the hand shows what it would face if everyone between folded. The box itself
   * goes back to that seat's decision. list: { name, stack, acting, actions, jump: { node, took, actions } }; go(node) opens a decision.
   */
  function seats(box, list, go) {
    box.innerHTML = list.map(({ name, stack, acting, actions, jump }) => {
      const to = acting ? -1 : jump?.node ?? -1, all = acting ? actions : to >= 0 ? jump.actions : [];
      const lines = all.map((a, i) => { const cls = acting ? 'is-acting' : i === jump.took ? 'taken' : 'ahead'; return a.child >= 0 ? `<button class="${cls}" data-node="${a.child}" style="--of:${colour(a)}">${a.label}</button>` : `<span class="${cls}" style="--of:${colour(a)}">${a.label}</span>`; });
      return `<div class="seat${acting ? ' is-acting' : ''}"${to >= 0 ? ` data-node="${to}"` : ''}><div class="who">${to >= 0 ? `<button class="pos" data-node="${to}" aria-label="${name}’s decision">${name}</button>` : `<span class="pos"${acting ? ' aria-current="step"' : ''}>${name}</span>`}<span class="bb">${stack}bb</span></div><div class="lines">${lines.join('')}</div></div>`;
    }).join('');
    // The buttons inside a box lead somewhere of their own, so the nearest one counts.
    box.onclick = (e) => { const x = e.target.closest('[data-node]'); if (x) go(Number(x.dataset.node)); };
  }
  globalThis.VIEW = { colour, swatch, bar, seats };
}
