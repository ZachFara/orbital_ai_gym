import { describe, expect, it } from "vitest";
import { makeEnv } from "../src";
import { AutoFramer, Camera, edgeMarker, levelSpan, MIN_SPAN, pickLevel, type FrameInput } from "../src/render/camera";
import { fmt, freeSpot, km, type Rect } from "../src/render/format";
import { orbitPath } from "../src/render/orbit";
import { buildRocketGeom } from "../src/render/rocket";
import { interpolate } from "../src/render/source";
import { reliefAmplitude, ridgeHeight, seedOf } from "../src/render/terrain";
import { ROCKETS } from "../src/presets";

describe("camera math", () => {
  it("world <-> screen round trips and y is flipped", () => {
    const c = new Camera(800, 600);
    c.cx = 1000;
    c.cy = -500;
    c.span = 2000;
    const [sx, sy] = c.toScreen(1500, 200);
    const [wx, wy] = c.toWorld(sx, sy);
    expect(wx).toBeCloseTo(1500);
    expect(wy).toBeCloseTo(200);
    expect(c.toScreen(1000, -500)).toEqual([400, 300]);
    expect(c.toScreen(1000, -400)[1]).toBeLessThan(300);
  });

  it("zooms about the cursor: the point under it stays put, and Manual is on", () => {
    const c = new Camera(800, 600);
    c.span = 5000;
    const before = c.toWorld(620, 140);
    c.zoomAbout(620, 140, 4);
    const after = c.toWorld(620, 140);
    expect(after[0]).toBeCloseTo(before[0], 6);
    expect(after[1]).toBeCloseTo(before[1], 6);
    expect(c.span).toBeCloseTo(1250);
    expect(c.mode).toBe("manual");
  });

  it("clamps zoom between ~200 m and the system scale", () => {
    const c = new Camera();
    c.maxSpan = 1e7;
    c.zoomAbout(0, 0, 1e9);
    expect(c.span).toBe(MIN_SPAN);
    c.zoomAbout(0, 0, 1e-9);
    expect(c.span).toBe(1e7);
  });

  it("drag pans the world with the finger", () => {
    const c = new Camera(800, 600);
    c.span = 400; // 1 m = 1 px
    c.panBy(100, 50);
    expect(c.cx).toBeCloseTo(-100);
    expect(c.cy).toBeCloseTo(50);
    expect(c.mode).toBe("manual");
  });

  it("Auto eases to the target, Manual ignores it, focus() glides back with Auto on", () => {
    const c = new Camera();
    const target = { cx: 0, cy: 0, span: 1500 };
    c.update(target, 0.016);
    c.zoomAbout(100, 100, 2);
    c.panBy(50, 0);
    const parked = { cx: c.cx, cy: c.cy, span: c.span };
    c.update({ ...target, cx: 99 }, 1);
    expect(c.cx).toBe(parked.cx); // Manual: untouched
    c.focus();
    expect(c.mode).toBe("auto");
    for (let i = 0; i < 600; i++) c.update(target, 0.016);
    expect(c.cx).toBeCloseTo(0, 1);
    expect(c.span).toBeCloseTo(1500, 0);
  });

  it("Auto follows a moving target without lag", () => {
    const c = new Camera();
    c.update({ cx: 0, cy: 0, span: 1500 }, 0.016);
    for (let i = 1; i <= 100; i++) c.update({ cx: i * 40, cy: 0, span: 1500 }, 0.016);
    expect(c.cx).toBeCloseTo(4000, 3);
  });

  it("edgeMarker is null on screen and points at the rocket when off", () => {
    expect(edgeMarker(800, 600, 20, 400, 300)).toBeNull();
    const e = edgeMarker(800, 600, 20, 2000, 300)!;
    expect(e.x).toBeCloseTo(780);
    expect(e.y).toBeCloseTo(300);
    expect(e.angle).toBeCloseTo(0);
    const up = edgeMarker(800, 600, 20, 400, -900)!;
    expect(up.y).toBeCloseTo(20);
    expect(up.angle).toBeLessThan(0);
  });
});

describe("auto framing", () => {
  it("zoom levels are discrete with hysteresis", () => {
    const l = pickLevel(900, null);
    expect(levelSpan(l)).toBeGreaterThan(450);
    expect(pickLevel(900 * 1.15, l)).toBe(l);
    expect(pickLevel(900 * 0.8, l)).toBe(l);
    expect(pickLevel(900 * 4, l)).toBeGreaterThan(l);
  });

  const base: FrameInput = {
    rx: 0, ry: 600_000, alt: 500, vr: -50, returning: true, terminal: false, rocketSpan: 5000,
    mapSpan: 1e6, mapBlend: 0, focus: [0, 0], focusBlend: 0, up: [0, 1],
  };
  it("takes a landing close-up on the way down and leaves it when climbing away", () => {
    const f = new AutoFramer();
    const down = f.update(base, 0.016);
    expect(f.landing).toBe(true);
    expect(down.span).toBeLessThan(base.rocketSpan);
    const low = f.update({ ...base, alt: 60, vr: -3 }, 0.016);
    expect(low.span).toBeLessThanOrEqual(down.span);
    f.update({ ...base, alt: 6000, vr: 80, returning: false }, 0.016);
    expect(f.landing).toBe(false);
  });

  it("does not lurch: zoom level holds while altitude creeps", () => {
    const f = new AutoFramer();
    const spans = new Set<number>();
    for (let a = 0; a < 3000; a += 10) spans.add(f.update({ ...base, alt: a, vr: 50, returning: false, rocketSpan: 900 + 1.9 * a }, 0.016).span);
    expect(spans.size).toBeLessThanOrEqual(4);
  });
});

describe("formatting and labels", () => {
  it("never prints negative zero or a plus on zero", () => {
    expect(fmt(-0.04, 1)).toBe("0.0");
    expect(fmt(0.2, 0, true)).toBe("0");
    expect(fmt(5.4, 0, true)).toBe("+5");
    expect(fmt(-5.4, 0, true)).toBe("-5");
    expect(km(2345)).toBe("2.3 km");
    expect(km(23_456)).toBe("23 km");
  });

  it("freeSpot nudges a label clear, or gives up", () => {
    const r: Rect = { x: 10, y: 100, w: 60, h: 16 };
    expect(freeSpot(r, [])).toEqual(r);
    const down = freeSpot(r, [{ x: 0, y: 95, w: 100, h: 20 }])!;
    expect(down.y).toBe(116);
    const wall: Rect[] = [{ x: 0, y: 0, w: 500, h: 500 }];
    expect(freeSpot(r, wall)).toBeNull();
  });
});

describe("terrain", () => {
  it("is deterministic per body and keeps the site flat", () => {
    const s = seedOf("moon");
    expect(seedOf("moon")).toBe(s);
    expect(seedOf("mars")).not.toBe(s);
    const amp = reliefAmplitude(160_000);
    const a = [0, 1, 2, 3].map((i) => ridgeHeight(s, i * 777, amp, 0, [0]));
    expect(a).toEqual([0, 1, 2, 3].map((i) => ridgeHeight(s, i * 777, amp, 0, [0])));
    expect(ridgeHeight(s, 50, amp, 0, [0])).toBe(0);
    expect(Math.max(...Array.from({ length: 400 }, (_, i) => ridgeHeight(s, i * 97, amp)))).toBeLessThanOrEqual(amp);
  });
});

describe("orbit path and rockets", () => {
  it("a circular orbit is a closed ellipse with Ap = Pe", () => {
    const mu = 3.5316e12;
    const R = 600_000;
    const r = R + 100_000;
    const p = orbitPath({ mu, bodyR: R, bx: 0, by: 0, rx: r, ry: 0, vx: 0, vy: Math.sqrt(mu / r), minApo: 1000, rLim: 1e7 })!;
    expect(p.periAlt).toBeCloseTo(100_000, -1);
    expect(p.apoAlt).toBeCloseTo(100_000, -1);
    expect(p.pts[0][0]).toBeCloseTo(p.pts[p.pts.length - 1][0], 3);
  });

  it("each preset gets its own stack, longer for more propellant", () => {
    const g = Object.fromEntries(Object.values(ROCKETS).map((r) => [r.name, buildRocketGeom(r)]));
    expect(new Set(Object.values(g).map((x) => x.total.toFixed(2))).size).toBe(4);
    expect(g.mars.stages.length).toBe(3);
    const e = g.easy;
    expect(e.stages[0].y1 - e.stages[0].y0).toBeGreaterThan(e.stages[1].y1 - e.stages[1].y0);
    expect(e.total).toBeGreaterThan(10);
  });

  it("interpolates between sim steps", () => {
    const env = makeEnv("orbital_gym/TwoStageToOrbit-v0");
    env.reset();
    const prev = { ...env.sim.vehicle };
    for (let i = 0; i < 5; i++) env.step([1, 1, 0]);
    const cur = env.sim.vehicle;
    const mid = interpolate(prev, cur, 0.5);
    expect(mid.ry).toBeCloseTo((prev.ry + cur.ry) / 2);
    expect(interpolate(prev, cur, 1).ry).toBeCloseTo(cur.ry);
  });
});

describe("camera rotation", () => {
  it("a rotated view still round-trips and puts the rotated 'up' on screen-up", () => {
    const c = new Camera(800, 600);
    c.cx = 10;
    c.cy = 20;
    c.span = 400;
    c.rot = Math.PI / 2 - 0.3; // surface "up" at world angle 0.3 maps to screen-up
    const [sx, sy] = c.toScreen(100, -50);
    const [wx, wy] = c.toWorld(sx, sy);
    expect(wx).toBeCloseTo(100);
    expect(wy).toBeCloseTo(-50);
    const [ux, uy] = c.toScreen(10 + 100 * Math.cos(0.3), 20 + 100 * Math.sin(0.3));
    expect(ux).toBeCloseTo(400);
    expect(uy).toBeLessThan(300);
    const before = c.toWorld(620, 140);
    c.zoomAbout(620, 140, 3);
    expect(c.toWorld(620, 140)[0]).toBeCloseTo(before[0], 6);
  });
});
