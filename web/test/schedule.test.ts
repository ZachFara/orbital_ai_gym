import { describe, expect, it } from "vitest";
import { frameSchedule, interest, type StepSample } from "../src/app/schedule";

const coast = (n: number): StepSample[] => Array.from({ length: n }, () => ({ stage: 0, throttle: 0, altitude: 200_000 }));

describe("clip schedule", () => {
  it("marks the start, the end, staging and low passes", () => {
    const s = coast(1000);
    s[500] = { stage: 1, throttle: 0, altitude: 200_000 };
    for (let i = 501; i < 1000; i++) s[i] = { ...s[i], stage: 1 };
    const v = interest(s);
    expect(v[0]).toBe(1);
    expect(v[999]).toBe(1);
    expect(v[505]).toBe(1);
    expect(v[300]).toBe(0);
    s[300] = { stage: 0, throttle: 1, altitude: 1000 };
    expect(interest(s)[300]).toBe(0.6);
  });

  it("is monotone, hits exactly `frames` frames, ends on the last step, and dwells on interesting steps", () => {
    const s = coast(6000);
    const v = interest(s);
    const sched = frameSchedule(v, 450);
    expect(sched).toHaveLength(450);
    expect(sched.every((x, i) => i === 0 || x >= sched[i - 1])).toBe(true);
    expect(sched[0]).toBeCloseTo(0, 5);
    expect(sched[449]).toBe(6000);
    const stepsPerFrame = (a: number, b: number) => (sched[b] - sched[a]) / (b - a);
    expect(stepsPerFrame(0, 20)).toBeLessThan(2); // launch: about real time
    expect(stepsPerFrame(150, 250)).toBeGreaterThan(20); // coast: fast
    expect(stepsPerFrame(420, 449)).toBeLessThan(2); // touchdown
  });

  it("handles empty and tiny runs", () => {
    expect(frameSchedule([], 100)).toEqual([0]);
    expect(frameSchedule([1, 1, 1], 100)).toHaveLength(100);
  });
});
