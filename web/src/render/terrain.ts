/** Seeded, deterministic surface relief (MIT-905). Visual only: the physics surface stays a sphere. */

function hash(seed: number, i: number): number {
  let h = (Math.imul(i, 0x27d4eb2d) ^ Math.imul(seed, 0x165667b1)) >>> 0;
  h = Math.imul(h ^ (h >>> 15), 0x85ebca6b) >>> 0;
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35) >>> 0;
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}

export function seedOf(name: string): number {
  let h = 2166136261;
  for (let i = 0; i < name.length; i++) h = Math.imul(h ^ name.charCodeAt(i), 16777619);
  return h >>> 0;
}

/** Smooth 1D value noise in [0, 1). */
function noise(seed: number, x: number): number {
  const i = Math.floor(x);
  const f = x - i;
  const u = f * f * (3 - 2 * f);
  return hash(seed, i) * (1 - u) + hash(seed, i + 1) * u;
}

/** Relief amplitude (m) for a body: small enough not to mislead, scaled gently with size. */
export const reliefAmplitude = (radius: number): number => Math.max(25, Math.min(140, radius * 2.5e-4));

/**
 * Height (m, >= 0) of the ridge line at arc position `arc` (m along the surface).
 * `flatAt` are arc positions (pad, landing site) kept clear so the vehicle never sits on a hill.
 */
export function ridgeHeight(seed: number, arc: number, amp: number, layer = 0, flatAt: readonly number[] = []): number {
  const s = seed + layer * 7919;
  const n = 0.5 * noise(s, arc / 1900) + 0.28 * noise(s + 1, arc / 620) + 0.14 * noise(s + 2, arc / 170) + 0.08 * noise(s + 3, arc / 45);
  let flat = 1;
  for (const f of flatAt) flat = Math.min(flat, Math.min(1, Math.max(0, (Math.abs(arc - f) - 120) / 500)));
  return amp * n * (1 - 0.35 * layer) * flat;
}

/** Deterministic star field in unit square coordinates: [x, y, radius px, brightness]. */
export function starField(n = 140, seed = 7): [number, number, number, number][] {
  return Array.from({ length: n }, (_, i) => [
    hash(seed, i * 4),
    hash(seed, i * 4 + 1),
    hash(seed, i * 4 + 2) < 0.3 ? 2 : 1,
    0.5 + 0.5 * hash(seed, i * 4 + 3),
  ]);
}
