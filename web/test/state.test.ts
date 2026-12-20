import { describe, expect, it } from "vitest";
import { MAX_LOG_STEPS, decodeHash, decodeLog, encodeHash, encodeLog, MAX_LOG_HASH, type RunState } from "../src/app/state";

const row = (...v: number[]) => Int8Array.from(v);

describe("URL state", () => {
  it("round-trips env, seed, site and mode", async () => {
    const s: RunState = { env: "orbital_gym/MoonLandingFromOrbit-v1", seed: 42, mode: "ai", site: -1.2345678901234 };
    const back = await decodeHash(await encodeHash(s));
    expect(back).toEqual(s);
  });

  it("defaults: fly mode, seed 0; no env means no run", async () => {
    expect(await decodeHash("#env=ToMoon-v1")).toEqual({ env: "orbital_gym/ToMoon-v1", seed: 0, mode: "fly" });
    // the hash is short; the namespaced form is accepted too
    expect(await decodeHash("#env=orbital_gym/ToMoon-v1")).toEqual({ env: "orbital_gym/ToMoon-v1", seed: 0, mode: "fly" });
    expect(await encodeHash({ env: "orbital_gym/ToMoon-v1", seed: 3, mode: "ai" })).toBe("#env=ToMoon-v1&seed=3&mode=ai");
    expect(await decodeHash("")).toBeNull();
    expect(await decodeHash("#seed=3")).toBeNull();
    expect((await decodeHash("#env=x&seed=abc&mode=nope"))!.seed).toBe(0);
  });

  it("round-trips an action log exactly", async () => {
    const log = Array.from({ length: 900 }, (_, i) => row(i < 300 ? 127 : -127, 127, i % 50 === 0 ? 30 : 0, i === 500 ? 1 : 0));
    const back = await decodeLog(await encodeLog(log));
    expect(back.length).toBe(log.length);
    log.forEach((r, i) => expect(Array.from(back[i])).toEqual(Array.from(r)));
    const s: RunState = { env: "orbital_gym/OrbitAndReturn-v0", seed: 0, mode: "fly", log };
    const h = await encodeHash(s);
    expect(h.length).toBeLessThan(MAX_LOG_HASH);
    expect((await decodeHash(h))!.log!.length).toBe(900);
  });

  it("falls back to start-only when the log is too long, and survives a damaged log", async () => {
    let x = 12345;
    const noisy = Array.from({ length: 4000 }, () => row(...[0, 1, 2, 3].map(() => ((x = (x * 1103515245 + 12345) >>> 0) >> 16) % 255 - 127)));
    const h = await encodeHash({ env: "orbital_gym/ToMars-v0", seed: 1, mode: "fly", log: noisy });
    expect(h).not.toContain("log=");
    const bad = await decodeHash("#env=ToMars-v0&log=@@@");
    expect(bad).toEqual({ env: "orbital_gym/ToMars-v0", seed: 0, mode: "fly" });
  });

  const b64url = (b: Uint8Array) => btoa(String.fromCharCode(...b)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
  const deflate = async (b: Uint8Array) => new Uint8Array(await new Response(new Blob([b as BlobPart]).stream().pipeThrough(new CompressionStream("deflate-raw"))).arrayBuffer());
  const start = { env: "orbital_gym/ToMars-v0", seed: 0, mode: "fly" };

  it("drops an oversize hash, a deflate bomb and an RLE bomb", async () => {
    expect(await decodeHash(`#env=ToMars-v0&log=${"A".repeat(7000)}`)).toEqual(start);
    // 3 MB of zeros deflates to a few kB but must not be expanded
    const bomb = b64url(await deflate(new Uint8Array(3 * 1024 * 1024)));
    expect(bomb.length).toBeLessThan(6000);
    expect(await decodeHash(`#env=ToMars-v0&log=${bomb}`)).toEqual(start);
    // 255-step runs, enough of them to pass the step limit while staying under the byte cap
    const rows = Math.ceil(MAX_LOG_STEPS / 255) + 1;
    const rle = new Uint8Array(rows * 5);
    for (let i = 0; i < rows; i++) rle[i * 5] = 255;
    expect(rle.length).toBeLessThan(64 * 1024);
    expect(await decodeHash(`#env=ToMars-v0&log=${b64url(await deflate(rle))}`)).toEqual(start);
  });
});
