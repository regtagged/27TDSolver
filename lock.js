/**
 * The published solve is encrypted, because anyone can fetch a file from a public site
 * whatever the page in front of it says. One shared passphrase opens it; there are no
 * accounts. Runs in the browser and in node.
 */
const TURNS = 600000;
const text = new TextEncoder();
const b64 = (u8) => btoa(String.fromCharCode(...u8));
const raw = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

/** Capitals, extra spaces and dashes do not matter, so it can be read out or typed on a phone. */
export const tidy = (pass) => pass.toLowerCase().split(/[\s-]+/).filter(Boolean).join(' ');

/** The key as text, for keeping on a device that has already been let in. */
export async function keyFrom(pass, salt) {
  const base = await crypto.subtle.importKey('raw', text.encode(tidy(pass)), 'PBKDF2', false, ['deriveBits']);
  return b64(new Uint8Array(await crypto.subtle.deriveBits({ name: 'PBKDF2', hash: 'SHA-256', salt: raw(salt), iterations: TURNS }, base, 256)));
}
const use = (key) => crypto.subtle.importKey('raw', raw(key), 'AES-GCM', false, ['encrypt', 'decrypt']);

export async function seal(key, data) {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const body = new Uint8Array(await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await use(key), data));
  const out = new Uint8Array(12 + body.length); out.set(iv); out.set(body, 12); return out;
}
/** Throws if the key is wrong or the data was damaged. */
export async function unseal(key, data) {
  return new Uint8Array(await crypto.subtle.decrypt({ name: 'AES-GCM', iv: data.subarray(0, 12) }, await use(key), data.subarray(12)));
}

export const newSalt = () => b64(crypto.getRandomValues(new Uint8Array(16)));
/** What the manifest carries so a passphrase can be checked before anything downloads. */
export const makeLock = async (key, salt) => ({ salt, check: b64(await seal(key, text.encode('open'))) });
export const fits = (lock, key) => unseal(key, raw(lock.check)).then(() => true, () => false);
