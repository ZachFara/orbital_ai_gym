/**
 * Shareable run state in the URL hash: `#env=ToMoon-v1&seed=3&site=0.5&mode=ai[&log=...]`.
 * `log` is a Fly action log (int8 per channel, run-length coded, deflated, base64url) so a recipient can
 * watch the exact flight; it is left out when the link would get too long.
 */

import { fullId, shortId } from "../ids";

export type Mode = "fly" | "auto" | "ai";

export interface RunState {
  env: string;
  seed: number;
  mode: Mode;
  /** Landing-site angle override (rad), ToMoon / ToMars only. */
  site?: number;
  /** Fly actions, one row per step: [throttle-ish, radial, tangential, stage], each int8 (value / 127). */
  log?: Int8Array[];
}

/** Longest hash (chars) Share will produce with an action log before falling back to start-only. */
export const MAX_LOG_HASH = 6000;
export const CHANNELS = 4;
/** Longest Fly run (the env's step limit) and the most decompressed bytes a log may expand to. Links are untrusted input. */
export const MAX_LOG_STEPS = 100_000;
const MAX_LOG_BYTES = 64 * 1024;

const b64 = (b: Uint8Array): string => {
  let s = "";
  for (const x of b) s += String.fromCharCode(x);
  return btoa(s).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
};
const unb64 = (s: string): Uint8Array => Uint8Array.from(atob(s.replace(/-/g, "+").replace(/_/g, "/")), (c) => c.charCodeAt(0));

async function pipe(data: Uint8Array, stream: CompressionStream | DecompressionStream, cap = Infinity): Promise<Uint8Array> {
  const reader = new Blob([data as BlobPart]).stream().pipeThrough(stream).getReader();
  const parts: Uint8Array[] = [];
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    n += value.length;
    if (n > cap) {
      await reader.cancel();
      throw new Error("log too large");
    }
    parts.push(value);
  }
  const out = new Uint8Array(n);
  let o = 0;
  for (const p of parts) (out.set(p, o), (o += p.length));
  return out;
}

/** Rows of int8 channels -> compact string. Identical neighbouring rows collapse to (count, row). */
export async function encodeLog(rows: readonly Int8Array[]): Promise<string> {
  const out: number[] = [];
  for (let i = 0; i < rows.length; ) {
    let n = 1;
    while (i + n < rows.length && n < 255 && rows[i + n].every((v, k) => v === rows[i][k])) n++;
    out.push(n, ...Array.from(rows[i], (v) => v & 0xff));
    i += n;
  }
  return b64(await pipe(Uint8Array.from(out), new CompressionStream("deflate-raw")));
}

/** Throws on anything oversize or malformed (callers fall back to start-only). */
export async function decodeLog(s: string): Promise<Int8Array[]> {
  if (s.length > MAX_LOG_HASH) throw new Error("log too long");
  const raw = await pipe(unb64(s), new DecompressionStream("deflate-raw"), MAX_LOG_BYTES);
  const rows: Int8Array[] = [];
  for (let i = 0; i + CHANNELS < raw.length; i += CHANNELS + 1) {
    if (rows.length + raw[i] > MAX_LOG_STEPS) throw new Error("log too many steps");
    const row = Int8Array.from(raw.subarray(i + 1, i + 1 + CHANNELS));
    for (let n = 0; n < raw[i]; n++) rows.push(row);
  }
  return rows;
}

export async function encodeHash(s: RunState): Promise<string> {
  const p = new URLSearchParams({ env: shortId(s.env), seed: String(s.seed), mode: s.mode });
  if (s.site !== undefined) p.set("site", String(s.site));
  const start = "#" + p.toString();
  if (!s.log?.length) return start;
  const full = `${start}&log=${await encodeLog(s.log)}`;
  return full.length <= MAX_LOG_HASH ? full : start;
}

/** Parse a hash; null when it names no run. Unknown or malformed fields fall back to defaults. */
export async function decodeHash(hash: string): Promise<RunState | null> {
  const p = new URLSearchParams(hash.replace(/^#/, ""));
  const env = p.get("env");
  if (!env) return null;
  const mode = p.get("mode");
  const seed = Number(p.get("seed") ?? 0);
  const site = p.get("site");
  const s: RunState = {
    env: fullId(env), // old short links (`ToMoon-v1`) and namespaced ones both work
    seed: Number.isFinite(seed) ? Math.trunc(seed) : 0,
    mode: mode === "auto" || mode === "ai" ? mode : "fly",
  };
  if (site !== null && Number.isFinite(Number(site))) s.site = Number(site);
  const log = p.get("log");
  if (log) {
    try {
      s.log = await decodeLog(log);
    } catch {
      /* a damaged log: start-only */
    }
  }
  return s;
}
