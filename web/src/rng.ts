/**
 * numpy's default_rng (PCG64 seeded through SeedSequence) and the four Generator calls the practice
 * envs make on reset: random(), uniform(), integers(n) and normal(). Bit-exact with numpy 2.x, so a
 * seed picks the same start state in the browser as in Python (checked in test/rng.test.ts).
 */

import { FI_DOUBLE, KI_DOUBLE, WI_DOUBLE, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R } from "./ziggurat";

const M32 = 0xffffffff;
const M64 = (1n << 64n) - 1n;
const M128 = (1n << 128n) - 1n;
const PCG_MULT = (2549297995355413924n << 64n) | 4865540595714422341n;

const mul32 = (a: number, b: number): number => Number((BigInt(a) * BigInt(b)) & 0xffffffffn);

/** numpy SeedSequence(seed).generate_state(4, uint64), for a non-negative int seed below 2^32. */
function seedState(seed: number): bigint[] {
  if (!Number.isInteger(seed) || seed < 0 || seed > M32) throw new Error(`seed must be an integer in [0, 2^32): ${seed}`);
  let hc = 0x43b0d7e5;
  const hashmix = (v: number): number => {
    v = (v ^ hc) >>> 0;
    hc = mul32(hc, 0x931e8875);
    v = mul32(v, hc);
    return (v ^ (v >>> 16)) >>> 0;
  };
  const mix = (x: number, y: number): number => {
    const r = (mul32(0xca01f9dd, x) - mul32(0x4973f715, y)) >>> 0;
    return (r ^ (r >>> 16)) >>> 0;
  };
  const pool = [hashmix(seed), hashmix(0), hashmix(0), hashmix(0)];
  for (let s = 0; s < 4; s++)
    for (let d = 0; d < 4; d++) if (s !== d) pool[d] = mix(pool[d], hashmix(pool[s]));
  let hb = 0x8b51f9dd;
  const words: number[] = [];
  for (let i = 0; i < 8; i++) {
    let v = (pool[i % 4] ^ hb) >>> 0;
    hb = mul32(hb, 0x58f38ded);
    v = mul32(v, hb);
    words.push((v ^ (v >>> 16)) >>> 0);
  }
  return [0, 1, 2, 3].map((k) => BigInt(words[2 * k]) | (BigInt(words[2 * k + 1]) << 32n));
}

export class Generator {
  private state: bigint;
  private readonly inc: bigint;
  private hasU32 = false;
  private u32 = 0;

  constructor(seed: number) {
    const v = seedState(seed);
    this.inc = ((((v[2] << 64n) | v[3]) << 1n) | 1n) & M128;
    this.state = 0n;
    this.step();
    this.state = (this.state + ((v[0] << 64n) | v[1])) & M128;
    this.step();
  }

  private step(): void {
    this.state = (this.state * PCG_MULT + this.inc) & M128;
  }

  nextU64(): bigint {
    this.step();
    const x = (this.state >> 64n) ^ (this.state & M64);
    const rot = this.state >> 122n;
    return ((x >> rot) | (x << ((64n - rot) & 63n))) & M64;
  }

  private nextU32(): number {
    if (this.hasU32) {
      this.hasU32 = false;
      return this.u32;
    }
    const n = this.nextU64();
    this.hasU32 = true;
    this.u32 = Number(n >> 32n);
    return Number(n & 0xffffffffn);
  }

  /** Uniform in [0, 1) with 53 random bits. */
  random(): number {
    return Number(this.nextU64() >> 11n) * (1.0 / 9007199254740992.0);
  }

  uniform(low: number, high: number): number {
    return low + (high - low) * this.random();
  }

  /** Uniform integer in [0, n) (numpy's masked-free Lemire path for n <= 2^32). */
  integers(n: number): number {
    const rng = n - 1;
    if (rng === 0) return 0;
    if (rng > M32) throw new Error("integers(n): n > 2^32 not supported");
    const excl = BigInt(n);
    let m = BigInt(this.nextU32()) * excl;
    let leftover = Number(m & 0xffffffffn);
    if (leftover < n) {
      const threshold = (M32 - rng) % n;
      while (leftover < threshold) {
        m = BigInt(this.nextU32()) * excl;
        leftover = Number(m & 0xffffffffn);
      }
    }
    return Number(m >> 32n);
  }

  standardNormal(): number {
    for (;;) {
      let r = this.nextU64();
      const idx = Number(r & 0xffn);
      r >>= 8n;
      const sign = Number(r & 1n);
      const rabs = Number((r >> 1n) & 0x000fffffffffffffn);
      let x = rabs * WI_DOUBLE[idx];
      if (sign) x = -x;
      if (rabs < KI_DOUBLE[idx]) return x;
      if (idx === 0) {
        for (;;) {
          const xx = -ZIGGURAT_NOR_INV_R * Math.log1p(-this.random());
          const yy = -Math.log1p(-this.random());
          if (yy + yy > xx * xx) return (rabs >> 8) & 1 ? -(ZIGGURAT_NOR_R + xx) : ZIGGURAT_NOR_R + xx;
        }
      } else if ((FI_DOUBLE[idx - 1] - FI_DOUBLE[idx]) * this.random() + FI_DOUBLE[idx] < Math.exp(-0.5 * x * x)) {
        return x;
      }
    }
  }

  normal(loc: number, scale: number): number {
    return loc + scale * this.standardNormal();
  }
}
