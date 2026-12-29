/** Hands of 2-7 by their ranks alone. */
const NONE = 65535;

/** What every class of hand is made of, and what it makes with one or two new cards by rank, flushes left out. */
export class Shapes {
  constructor(v) {
    const { NC, cid, strength, keep } = v; const CH = Array.from({ length: 20 }, () => new Array(6).fill(0)); for (let n = 0; n < 20; n += 1) for (let k = 0; k < 6; k += 1) CH[n][k] = k === 0 ? 1 : n === 0 ? 0 : CH[n - 1][k - 1] + CH[n - 1][k];
    const row = (r) => { let at = 0; for (let i = 0; i < 5; i += 1) at += CH[r[i] + i][i + 1]; return at; };
    Object.assign(this, { r: new Uint8Array(5 * NC), st: strength, d4: new Uint16Array(NC), d3: new Uint16Array(NC), kind: new Uint8Array(NC), fine: new Uint8Array(NC), one: new Uint16Array(13 * NC).fill(NONE), two: new Uint16Array(91 * NC).fill(NONE) });
    const code = (d, k) => { let x = 0; for (let i = k - 1; i >= 0; i -= 1) x = x * 13 + (d[i] ?? 12); return x; }; const r = [0, 0, 0, 0, 0]; const x = [0, 0, 0, 0, 0];
    const make = (held, w, a, b) => { for (let i = 0; i < w; i += 1) x[i] = held[i]; x[w] = a; if (w === 3) x[4] = b; x.sort((p, q) => p - q); return x[0] === x[4] ? NONE : strength[cid[row(x)]]; };
    for (r[0] = 0; r[0] < 13; r[0] += 1) for (r[1] = r[0]; r[1] < 13; r[1] += 1) for (r[2] = r[1]; r[2] < 13; r[2] += 1) for (r[3] = r[2]; r[3] < 13; r[3] += 1) for (r[4] = r[3]; r[4] < 13; r[4] += 1) {
      if (r[0] === r[4]) continue; const d = [...new Set(r)]; const at = row(r);
      for (let fl = 0; fl < (d.length === 5 ? 2 : 1); fl += 1) {
        const c = cid[at + fl * 6188]; this.r.set(r, 5 * c); this.d4[c] = code(d, 4); this.d3[c] = code(d, 3); const kind = d.length === 5 && d[4] <= 8 ? 0 : d.length >= 4 && d[3] <= 7 ? 1 : 2; this.kind[c] = kind; const t4 = d.length >= 4 ? d[3] : 12;
        this.fine[c] = kind === 0 ? (d[4] <= 6 ? 0 : 1) : kind === 1 ? (t4 <= 5 ? 2 : t4 === 6 ? 3 : 4) : d.length >= 3 && d[2] <= 6 ? 5 : 6;
        for (let k = 1; k < 3; k += 1) { const m = keep[(2 * NC + c) * 6 + k]; const held = r.filter((_, i) => m >> i & 1); if (k === 1) for (let a = 0; a < 13; a += 1) this.one[13 * c + a] = make(held, 4, a, 0); else for (let a = 0, i = 0; a < 13; a += 1) for (let b = a; b < 13; b += 1, i += 1) this.two[91 * c + i] = make(held, 3, a, b); }
      }
    }
  }

  /** How many cards of each rank a player who has seen these cannot rule out. Returns how many in all. */
  static left(lo, hi, out) { let z = 0; for (let c = 0; c < 13; c += 1) { let m = c < 6 ? lo >> 4 * c & 15 : c === 6 ? lo >> 24 & 3 | (hi & 3) << 2 : hi >> 4 * c - 26 & 15; let n = 4; for (; m; m &= m - 1) n -= 1; out[c] = n; z += n; } return z; }
}
