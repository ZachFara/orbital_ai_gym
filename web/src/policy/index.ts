/**
 * The trained lander's actor, run in the browser: the deterministic SB3 PPO action
 * (`predict(obs, deterministic=True)`) as float64 math over the weights scripts/export_policy.py wrote.
 *
 * SB3 does: obs -> (VecNormalize: clip((obs - mean) / sqrt(var + eps), +-clip), if the run used it)
 * -> policy_net (Linear + activation per hidden layer) -> action_net (Linear) = the Gaussian mean
 * -> clip to the action box. Nothing else (no squashing; BoundedPPO only changes training).
 */

export interface PolicyHeader {
  version: number;
  source: string;
  sourceSha256: string;
  vecnormSha256?: string;
  obsDim: number;
  actDim: number;
  activation: "tanh" | "relu";
  actionLow: number[];
  actionHigh: number[];
  normObs: boolean;
  clipObs?: number;
  epsilon?: number;
  tensors: { name: string; shape: number[]; offset: number }[];
}

interface Layer {
  w: Float64Array; // row-major [out, in]
  b: Float64Array;
  out: number;
  inn: number;
}

export class Policy {
  private readonly layers: Layer[] = [];
  private readonly mean?: Float64Array;
  private readonly invStd?: Float64Array;

  constructor(
    readonly header: PolicyHeader,
    payload: Float32Array,
  ) {
    const get = (name: string) => {
      const t = header.tensors.find((x) => x.name === name);
      if (!t) throw new Error(`policy file has no tensor ${name}`);
      const n = t.shape.reduce((a, b) => a * b, 1);
      return Float64Array.from(payload.subarray(t.offset, t.offset + n));
    };
    const weights = header.tensors.filter((t) => t.name.endsWith(".weight"));
    for (const t of weights) {
      this.layers.push({ w: get(t.name), b: get(t.name.replace(/weight$/, "bias")), out: t.shape[0], inn: t.shape[1] });
    }
    if (this.layers[0].inn !== header.obsDim || this.layers.at(-1)!.out !== header.actDim) {
      throw new Error("policy layer sizes do not match obsDim/actDim");
    }
    if (header.normObs) {
      this.mean = get("obsMean");
      const eps = header.epsilon!;
      this.invStd = get("obsVar").map((v) => 1 / Math.sqrt(v + eps));
    }
  }

  /** The unclipped Gaussian mean. */
  rawMean(obs: ArrayLike<number>): Float64Array {
    const h = this.header;
    if (obs.length !== h.obsDim) throw new Error(`policy wants ${h.obsDim} observations, got ${obs.length}`);
    let x = Float64Array.from(obs as ArrayLike<number>);
    if (this.mean) {
      const c = h.clipObs!;
      x = x.map((v, i) => Math.min(c, Math.max(-c, (v - this.mean![i]) * this.invStd![i])));
    }
    this.layers.forEach((l, k) => {
      const y = new Float64Array(l.out);
      for (let o = 0; o < l.out; o++) {
        let s = l.b[o];
        const row = o * l.inn;
        for (let i = 0; i < l.inn; i++) s += l.w[row + i] * x[i];
        y[o] = k === this.layers.length - 1 ? s : h.activation === "tanh" ? Math.tanh(s) : Math.max(0, s);
      }
      x = y;
    });
    return x;
  }

  /** The deterministic action, clipped to the action box (what `model.predict(obs, deterministic=True)` returns). */
  act(obs: ArrayLike<number>): number[] {
    const { actionLow: lo, actionHigh: hi } = this.header;
    return Array.from(this.rawMean(obs), (v, i) => Math.min(hi[i], Math.max(lo[i], v)));
  }
}

/** Parse an export (gzip detected and undone with DecompressionStream, like parseBank). */
export async function parsePolicy(data: ArrayBuffer | Uint8Array): Promise<Policy> {
  let bytes = data instanceof Uint8Array ? data : new Uint8Array(data);
  if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
    const stream = new Blob([bytes as BlobPart]).stream().pipeThrough(new DecompressionStream("gzip"));
    bytes = new Uint8Array(await new Response(stream).arrayBuffer());
  }
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const hlen = view.getUint32(0, true);
  const header: PolicyHeader = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + hlen)));
  if (header.version !== 1) throw new Error(`unsupported policy version ${header.version}`);
  const off = 4 + hlen + ((4 - ((4 + hlen) % 4)) % 4);
  // copy: the slice need not be 4-aligned in the caller's buffer
  return new Policy(header, new Float32Array(bytes.slice(off).buffer));
}

export async function loadPolicy(url: string | URL): Promise<Policy> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`cannot load ${url}: ${r.status}`);
  return parsePolicy(await r.arrayBuffer());
}
