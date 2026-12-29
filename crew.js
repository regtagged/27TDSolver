/**
 * Workers started by worker.js: the second solver and the cores of the last draw. A worker starts its own where the browser lets it. Some,
 * such as the one inside the Claude app, refuse that. There the page starts them, and they talk to whoever asked over a port of their own.
 */
const PAGE = '@page';
export const role = (self.name ?? '').replace(PAGE, '');
export const by = { page: (self.name ?? '').endsWith(PAGE) }; // page: whether the page has to start them

/** A worker running `file`, or what looks like one. */
export function hire(file, name) {
  if (!by.page) return new Worker(new URL(file, import.meta.url), { type: 'module', name });
  const { port1, port2 } = new MessageChannel(); const w = { onmessage: null, onerror: null, postMessage: (x, give = []) => port1.postMessage(x, give), terminate: () => port1.postMessage({ quit: true }) };
  port1.onmessage = ({ data }) => { if (data?.gone) w.onerror?.(data); else w.onmessage?.({ data }); };
  self.postMessage({ hire: { file, name }, port: port2 }, [port2]); return w;
}

/** The other end, once onmessage is set: a worker the page started takes its port and then answers there. */
export function listen() {
  if (!by.page) return; const hear = self.onmessage; const say = self.postMessage.bind(self);
  self.onmessage = ({ data: { port } }) => { self.postMessage = (x, give = []) => port.postMessage(x, give); port.onmessage = (e) => { if (e.data?.quit) { self.close(); return; } try { hear(e); } catch { port.postMessage({ gone: true }); } }; };
  say({ up: true });
}
