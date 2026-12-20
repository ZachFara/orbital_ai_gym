/** Number formatting, colour mixing and label collision avoidance (ports of the Python renderer helpers). */

export type RGB = readonly [number, number, number];

export const lerp = (a: number, b: number, t: number): number => a + (b - a) * t;
export const clamp = (x: number, lo: number, hi: number): number => Math.max(lo, Math.min(hi, x));

export const mix = (c1: RGB, c2: RGB, t: number): RGB => [lerp(c1[0], c2[0], t), lerp(c1[1], c2[1], t), lerp(c1[2], c2[2], t)];

export function css(c: RGB, alpha = 1): string {
  return `rgba(${Math.round(c[0])},${Math.round(c[1])},${Math.round(c[2])},${alpha})`;
}

/** Fixed-point text that never shows a negative zero ("-0.0", "+0"). */
export function fmt(x: number, nd = 0, sign = false): string {
  let v = Number(x.toFixed(nd));
  if (v === 0) v = 0;
  return (sign && v > 0 ? "+" : "") + v.toFixed(nd);
}

/** Distance in km, one decimal only when it is small enough to matter. */
export function km(metres: number): string {
  return `${fmt(metres / 1000, Math.abs(metres) < 10_000 ? 1 : 0)} km`;
}

export interface Rect {
  x: number;
  y: number;
  w: number;
  h: number;
}

export function overlaps(a: Rect, b: Rect): boolean {
  return a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h;
}

/** `rect`, or a copy nudged up or down to clear every rect in `taken`; null when nothing close by is free. */
export function freeSpot(rect: Rect, taken: readonly Rect[], step = rect.h): Rect | null {
  for (const k of [0, 1, -1, 2, -2]) {
    const r = { ...rect, y: rect.y + k * step };
    if (!taken.some((t) => overlaps(r, t))) return r;
  }
  return null;
}
