/** Which sim steps a short clip dwells on. Pure, so it is unit-tested. */

/** Interest per step in [0, 1]: thrusting, staging, the first seconds and the last ones, and low passes. */
export interface StepSample {
  stage: number;
  throttle: number;
  altitude: number;
}

export function interest(samples: readonly StepSample[]): number[] {
  const n = samples.length;
  const out = new Array<number>(n).fill(0);
  const mark = (i: number, v: number) => {
    if (i >= 0 && i < n) out[i] = Math.max(out[i], v);
  };
  for (let i = 0; i < n; i++) {
    const s = samples[i];
    if (s.throttle > 0.05) mark(i, 0.25);
    if (s.altitude < 2500 && i > 60) mark(i, 0.6); // landing or a low pass, not the launch climb
    if (i > 0 && s.stage !== samples[i - 1].stage) for (let k = -12; k <= 12; k++) mark(i + k, 1);
  }
  for (let i = 0; i < Math.min(n, 45); i++) mark(i, 1);
  for (let i = Math.max(0, n - 60); i < n; i++) mark(i, 1);
  return out;
}

/**
 * Sim-step position (0..n, fractional) for each of `frames` output frames. Dull stretches fly by, interesting ones
 * run at up to one step per frame; the last frame is exactly the end of the run.
 */
export function frameSchedule(interestPerStep: readonly number[], frames: number): number[] {
  const n = interestPerStep.length;
  if (n === 0 || frames < 2) return [n];
  const cost = interestPerStep.map((v) => 0.02 + 0.6 * v); // frames spent per step, before scaling
  const total = cost.reduce((a, b) => a + b, 0);
  const k = Math.min(frames / total, 1 / 0.62); // short runs are not slowed below ~1 frame per step
  const cum = [0];
  for (const c of cost) cum.push(cum[cum.length - 1] + c * k);
  const used = cum[n];
  const out: number[] = [];
  let i = 0;
  for (let f = 0; f < frames; f++) {
    const at = (f / (frames - 1)) * used;
    while (i < n - 1 && cum[i + 1] < at) i++;
    out.push(i + Math.min(1, Math.max(0, (at - cum[i]) / (cum[i + 1] - cum[i]))));
  }
  out[frames - 1] = n;
  return out;
}
