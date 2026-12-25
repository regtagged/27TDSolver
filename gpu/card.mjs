/**
 * An NVIDIA card in the place of a browser's, for trainer/turn.js under node: as much of WebGPU as that file uses, carried out by
 * gpu/card.cu. `const gpu = await card('./card')`, then use it as the device: new Turn(gpu, ...) or deal.gpu = gpu.
 */
import { spawn } from 'node:child_process';

const KINDS = ['top', 'flat', 'topFold', 'foldSum', 'drawP', 'reach', 'tab', 'prefix', 'warm', 'value', 'mean', 'hand', 'draw', 'up', 'stored', 'exact', 'valueX'];
globalThis.GPUBufferUsage ??= { MAP_READ: 1, COPY_SRC: 4, COPY_DST: 8, UNIFORM: 64, STORAGE: 128 }; globalThis.GPUMapMode ??= { READ: 1 };

/** The numbers a shader has written into its first lines, as card.cu's Con. */
function constants(code, groups) {
  const list = (name) => { const m = new RegExp(`const ${name}=array<[^(]*\\(([^;]*)\\);`).exec(code); if (!m) throw new Error(`no ${name}`); return m[1].replace(/array<u32,10>\(/g, '').replace(/\)/g, '').split(',').map((x) => Number(x.replace(/u$/, ''))); };
  const num = (name) => Number(new RegExp(`const ${name}=([\\d.]+)u?;`).exec(code)[1]); const LN = num('LN');
  const o = new ArrayBuffer((3 + 2 + 2 + 20 + 18 + 30 + 30 + 17 * 3) * 4); const i = new Int32Array(o); const f = new Float32Array(o); let at = 0; const ints = (x) => { i.set(x, at); at += x.length; }; const floats = (x, n = x.length) => { f.set(x, at); at += n; };
  ints([LN, groups]); floats([num('TC')]); ints(list('N')); ints(list('GC')); ints(list('BASE')); floats(list('FC')); floats(list('LC'), 9); ints(list('WHO')); ints(list('ROW')); ints(list('ORD')); ints(list('NEXT')); ints(list('ENODE')); ints(list('ELINE')); floats(list('EPAY')); return new Uint8Array(o);
}

export async function card(program, which = 0) {
  const child = spawn(program, [String(which)], { stdio: ['pipe', 'pipe', 'inherit'] }); let dead = null; const waits = []; let have = []; let size = 0;
  const feed = () => { while (waits.length && size >= waits[0].n) { const { n, ok } = waits.shift(); const o = new Uint8Array(n); let at = 0; while (at < n) { const x = have[0]; const k = Math.min(x.length, n - at); o.set(x.subarray(0, k), at); at += k; if (k === x.length) have.shift(); else have[0] = x.subarray(k); } size -= n; ok(o); } };
  child.stdout.on('data', (x) => { have.push(x); size += x.length; feed(); }); const stop = (why) => { dead ??= new Error(why); for (const w of waits.splice(0)) w.no(dead); }; child.on('exit', (c) => stop(`card stopped (${c})`)); child.on('error', (e) => stop(e.message)); child.stdin.on('error', () => {});
  const send = (x) => { if (dead) throw dead; child.stdin.write(x); }; const ask = (n) => new Promise((ok, no) => { if (dead) { no(dead); return; } waits.push({ n, ok, no }); feed(); });
  const word = (...x) => { const o = Buffer.alloc(x.reduce((z, y) => z + (typeof y === 'bigint' ? 8 : 4), 0)); let at = 0; for (const y of x) if (typeof y === 'bigint') at = o.writeBigUInt64LE(y, at); else at = o.writeUInt32LE(y, at); return o; };
  let next = 0; const free = []; let now = null; let run = null;
  const bytes = (x) => (x instanceof ArrayBuffer ? new Uint8Array(x) : new Uint8Array(x.buffer, x.byteOffset, x.byteLength));
  const buffer = ({ size: n, usage }) => { const b = { size: n }; if (usage & GPUBufferUsage.UNIFORM) { b.destroy = () => {}; b.data = new Uint8Array(48); return b; } b.id = free.pop() ?? next++; send(word(1, b.id, BigInt(n))); b.destroy = () => { if (b.id !== undefined) { send(word(4, b.id)); free.push(b.id); b.id = undefined; } }; b.mapAsync = async () => { send(word(3, b.id, BigInt(n))); b.got = await ask(n); }; b.getMappedRange = () => b.got.buffer; return b; };
  const encoder = () => ({ beginComputePass: () => ({ setPipeline(p) { run = p; }, setBindGroup(_, g) { this.g = g; }, end() {}, dispatchWorkgroups(x, y = 1, z = 1) { const key = run.key; if (now !== key) { send(Buffer.concat([word(5, 0), key.bytes])); now = key; } const [u, ...rest] = this.g; const h = new Uint32Array(16); h.set([x, y, z, rest.length, ...rest.map((b) => b.id)]); send(Buffer.concat([word(6, run.kind), Buffer.from(u.data), Buffer.from(h.buffer)])); } }), copyBufferToBuffer(a, _, b, __, n) { send(word(8, a.id, b.id, BigInt(n))); }, finish: () => null });
  const keys = new Map();
  return {
    limits: {}, lost: new Promise(() => {}), createBuffer: buffer, createShaderModule: ({ code }) => ({ code }), createBindGroup: ({ entries }) => entries.map((e) => e.resource.buffer), createCommandEncoder: encoder, pushErrorScope() {}, async popErrorScope() { return null; },
    createComputePipeline({ label, compute }) { const kind = KINDS.indexOf(label); if (kind < 0) throw new Error(`card.cu has no ${label}`); const { code } = compute.module; const groups = kind === 14 ? Number(/\+r\)\*(\d+)u/.exec(code)[1]) : 0; const head = code.slice(0, code.indexOf('fn T0')) + groups; let key = keys.get(head); if (!key) { if (keys.size > 8) keys.clear(); key = { bytes: constants(code, groups) }; keys.set(head, key); } return { kind, key, getBindGroupLayout: () => null }; },
    queue: { writeBuffer(b, at, x) { const y = bytes(x); if (b.data) { b.data.set(y); return; } send(word(2, b.id, BigInt(y.length))); send(Buffer.from(y)); }, submit() {}, async onSubmittedWorkDone() { send(word(7, 0)); await ask(4); } },
    close() { child.stdin.end(); },
  };
}
