/** Shared by the pages: light or dark, short help beside a control, and settings kept in the address. */
{
  const at = document.documentElement, ICONS = { light: '<circle cx="12" cy="12" r="4"/><path d="M12 3v1M12 20v1M3 12h1M20 12h1M5.6 5.6l.7.7M17.7 17.7l.7.7M5.6 18.4l.7-.7M17.7 6.3l.7-.7"/>', dark: '<path d="M20 14.5A8.5 8.5 0 0 1 9.5 4a8.5 8.5 0 1 0 10.5 10.5z"/>' };
  /** The button shows what it changes to. */
  function theme(button) {
    const show = () => { const to = at.dataset.theme === 'dark' ? 'light' : 'dark'; button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${ICONS[to]}</svg>`; button.title = to === 'light' ? 'Light mode' : 'Dark mode'; button.setAttribute('aria-label', button.title); }; show();
    button.onclick = () => { at.dataset.theme = at.dataset.theme === 'dark' ? 'light' : 'dark'; try { localStorage.setItem('td27-theme', at.dataset.theme); } catch { /* not kept */ } show(); };
    addEventListener('storage', (e) => { if (e.key === 'td27-theme' && e.newValue) { at.dataset.theme = e.newValue; show(); } });
  }
  /** Opens each help note under its button. */
  for (const b of document.querySelectorAll('[popovertarget]')) document.getElementById(b.getAttribute('popovertarget')).addEventListener('beforetoggle', (e) => { const p = b.getBoundingClientRect(); e.target.style.top = `${p.bottom + 4}px`; e.target.style.left = `${Math.max(8, Math.min(p.left, innerWidth - 348))}px`; });
  /** What the address says, or null when it says nothing. Keep it with keep({ name: value }): what is empty is left out. */
  const read = () => { const q = new URLSearchParams(location.search); return q.size ? Object.fromEntries(q) : null; };
  const keep = (values) => { const q = new URLSearchParams(Object.entries(values).filter(([, v]) => v !== '' && v !== null && v !== undefined && v !== false)); const to = q.size ? `?${q}` : location.pathname; if (to !== (location.search || location.pathname)) history.replaceState(null, '', to); };
  globalThis.UI = { theme, read, keep };
}
