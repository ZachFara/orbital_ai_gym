/** "Save clip": replay a finished run offscreen at a fixed size and record it with MediaRecorder. */

import { Renderer } from "../render/renderer";
import { sourceFromEnv } from "../render/source";
import { BANNERS } from "../render/hud";
import { byId } from "./catalog";
import { Session } from "./session";
import { frameSchedule, interest, type StepSample } from "./schedule";
import type { RunState } from "./state";

export const CLIP_SIZES = { wide: [576, 324], square: [720, 720] } as const;
export type ClipShape = keyof typeof CLIP_SIZES;

const FPS = 30;
export const CLIP_SECONDS = 15;
const TITLE_S = 1.4;
const CARD_S = 2.6;
/** Small text in a corner of every clip. Set `VITE_WATERMARK` at build time; empty until the site has a URL. */
const WATERMARK: string = (import.meta.env?.VITE_WATERMARK as string | undefined) ?? "";

const CTL = { throttle: 0, heading: 0, stage: false };

/** Best container the browser can record: MP4 where offered (small, plays everywhere), else WebM. */
export function pickMime(): { mime: string; ext: string } | null {
  if (typeof MediaRecorder === "undefined") return null;
  for (const [mime, ext] of [["video/mp4;codecs=avc1", "mp4"], ["video/mp4", "mp4"], ["video/webm;codecs=vp9", "webm"], ["video/webm;codecs=vp8", "webm"], ["video/webm", "webm"]] as const)
    if (MediaRecorder.isTypeSupported(mime)) return { mime, ext };
  return null;
}

/** Run once, quickly, to learn which steps are worth dwelling on. */
async function survey(cfg: RunState): Promise<StepSample[]> {
  const s = await Session.create(cfg);
  const out: StepSample[] = [];
  while (!s.ended && out.length < 120_000) {
    s.step(CTL);
    out.push({ stage: s.inner.sim.vehicle.stage, throttle: s.inner.sim.vehicle.throttleActual, altitude: s.info.altitude as number });
  }
  return out;
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number): void {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
}

function title(ctx: CanvasRenderingContext2D, w: number, h: number, name: string, a: number): void {
  ctx.save();
  ctx.globalAlpha = a;
  ctx.fillStyle = "rgba(5,7,16,0.55)";
  ctx.fillRect(0, 0, w, h);
  ctx.fillStyle = "#e6ebfa";
  ctx.textAlign = "center";
  ctx.font = `700 ${Math.round(w / 12)}px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif`;
  ctx.fillText("Orbital Gym", w / 2, h / 2 - w / 40);
  ctx.fillStyle = "#98a2c3";
  ctx.font = `500 ${Math.round(w / 26)}px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif`;
  ctx.fillText(name, w / 2, h / 2 + w / 22);
  ctx.restore();
}

function outcome(ctx: CanvasRenderingContext2D, w: number, h: number, name: string, st: ReturnType<Session["stats"]>, a: number): void {
  const [msg, col] = BANNERS[st.termination] ?? [(st.termination || "time_limit").replace(/_/g, " ").toUpperCase(), [214, 220, 235]];
  const bw = Math.min(w - 40, 460);
  const bh = 130;
  const x = (w - bw) / 2;
  const y = h * 0.16;
  ctx.save();
  ctx.globalAlpha = a;
  ctx.fillStyle = "rgba(10,13,24,0.9)";
  roundRect(ctx, x, y, bw, bh, 14);
  ctx.fill();
  ctx.strokeStyle = "#2c3556";
  ctx.stroke();
  ctx.textAlign = "center";
  ctx.fillStyle = "#98a2c3";
  ctx.font = "600 12px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif";
  ctx.fillText(name.toUpperCase(), w / 2, y + 22);
  ctx.fillStyle = `rgb(${col.join(",")})`;
  ctx.font = "700 30px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif";
  ctx.fillText(msg, w / 2, y + 62);
  ctx.fillStyle = "#dbe1f2";
  ctx.font = "600 16px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif";
  const mins = Math.floor(st.time / 60);
  ctx.fillText(`return ${st.ret.toFixed(1)}   \u00b7   \u0394v ${Math.round(st.dv)} m/s   \u00b7   ${mins}:${String(Math.floor(st.time % 60)).padStart(2, "0")}`, w / 2, y + 100);
  ctx.restore();
}

export interface ClipResult {
  blob: Blob;
  ext: string;
  seconds: number;
}

/** Record the run described by `cfg` (a Fly run must carry its `log`). `onProgress` gets 0..1. */
export async function recordClip(cfg: RunState, shape: ClipShape, onProgress: (p: number) => void = () => {}): Promise<ClipResult> {
  const fmt = pickMime();
  if (!fmt) throw new Error("this browser cannot record video");
  const [w, h] = CLIP_SIZES[shape];
  const name = byId(cfg.env)?.title ?? cfg.env;

  const samples = await survey(cfg);
  const body = Math.round((CLIP_SECONDS - TITLE_S - CARD_S) * FPS);
  const sched = frameSchedule(interest(samples), body);

  const s = await Session.create(cfg);
  const canvas = document.createElement("canvas");
  canvas.width = w;
  canvas.height = h;
  const r = new Renderer(canvas, [w, h]);
  r.banner = false;
  r.timeOffset = s.t0;
  r.reset();
  const ctx = canvas.getContext("2d")!;
  const stream = canvas.captureStream(FPS);
  const rec = new MediaRecorder(stream, { mimeType: fmt.mime, videoBitsPerSecond: 1_800_000 });
  const chunks: Blob[] = [];
  rec.ondataavailable = (e) => e.data.size && chunks.push(e.data);
  const stopped = new Promise<void>((res) => (rec.onstop = () => res()));

  const total = (TITLE_S + CARD_S) * FPS + body;
  // MediaRecorder stamps frames with the wall clock, so pace to absolute deadlines: the clip is as long as it says
  const t0 = performance.now();
  const until = (f: number) => new Promise<void>((res) => setTimeout(res, Math.max(0, t0 + ((f + 1) * 1000) / FPS - performance.now())));
  rec.start();
  let pos = 0;
  for (let f = 0; f < total; f++) {
    const bodyFrame = Math.min(body - 1, Math.max(0, f - Math.round(TITLE_S * FPS)));
    const target = f < TITLE_S * FPS ? 0 : sched[bodyFrame];
    s.advance(target - pos, CTL, 10_000);
    pos = target;
    const v = s.view();
    r.draw(sourceFromEnv(s.inner, s.info, v.vehicle, v.time), (f * 1000) / FPS);
    if (f < TITLE_S * FPS) title(ctx, w, h, name, Math.min(1, (TITLE_S * FPS - f) / (0.5 * FPS)));
    else if (f >= (CLIP_SECONDS - CARD_S) * FPS) outcome(ctx, w, h, name, s.stats(), Math.min(1, (f - (CLIP_SECONDS - CARD_S) * FPS) / (0.4 * FPS)));
    if (WATERMARK) {
      ctx.fillStyle = "rgba(219,225,242,0.7)";
      ctx.font = "600 12px ui-sans-serif, -apple-system, Helvetica, Arial, sans-serif";
      ctx.textAlign = "right";
      ctx.fillText(WATERMARK, w - 10, h - 10);
    }
    onProgress(f / total);
    await until(f);
  }
  rec.stop();
  await stopped;
  r.destroy();
  return { blob: new Blob(chunks, { type: fmt.mime.split(";")[0] }), ext: fmt.ext, seconds: total / FPS };
}
