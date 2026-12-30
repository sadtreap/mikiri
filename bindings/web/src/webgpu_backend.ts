/**
 * WebGPU compute backend for Mikiri v1.
 *
 * Uploads BF16 matrix weights packed as `u32` (2x uint16 per word) and FP32
 * embeddings/norms/biases directly into GPU storage buffers, keeps per-seat
 * `RingHistory` KV state resident on GPU, and dispatches `wgsl/mikiri_v1.wgsl`.
 */

import {
  type OutcomeManifest,
  type MikiriManifest,
  type ParsedMikiriPackage,
  type TensorRecord,
} from "./safetensors.ts";

// Minimal structural WebGPU types so this module typechecks cleanly with or without @webgpu/types.
export interface GpuAdapterLike {
  requestDevice(desc?: Record<string, unknown>): Promise<GpuDeviceLike>;
}
export interface GpuDeviceLike {
  pushErrorScope?(filter: "out-of-memory" | "validation" | "internal"): void;
  popErrorScope?(): Promise<{ message: string } | null>;
  createShaderModule(desc: { code: string }): unknown;
  createComputePipeline(desc: {
    layout: "auto";
    compute: { module: unknown; entryPoint: string; constants?: Record<string, number> };
  }): GpuPipelineLike;
  createBuffer(desc: { size: number; usage: number; mappedAtCreation?: boolean }): GpuBufferLike;
  createBindGroup(desc: { layout: unknown; entries: Array<{ binding: number; resource: { buffer: GpuBufferLike; offset?: number; size?: number } }> }): unknown;
  createCommandEncoder(): GpuCommandEncoderLike;
  queue: {
    writeBuffer(buffer: GpuBufferLike, offset: number, data: BufferSource): void;
    submit(commands: unknown[]): void;
    onSubmittedWorkDone?(): Promise<void>;
  };
  destroy(): void;
}
export interface GpuPipelineLike {
  getBindGroupLayout(index: number): unknown;
}
export interface GpuBufferLike {
  size: number;
  mapAsync(mode: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}
export interface GpuCommandEncoderLike {
  beginComputePass(): GpuComputePassLike;
  copyBufferToBuffer(src: GpuBufferLike, srcOff: number, dst: GpuBufferLike, dstOff: number, size: number): void;
  finish(): unknown;
}
export interface GpuComputePassLike {
  setPipeline(pipeline: GpuPipelineLike): void;
  setBindGroup(index: number, bg: unknown): void;
  dispatchWorkgroups(x: number, y?: number, z?: number): void;
  end(): void;
}

const GPU_USAGE_MAP_READ = 0x0001;
const GPU_USAGE_COPY_SRC = 0x0004;
const GPU_USAGE_COPY_DST = 0x0008;
const GPU_USAGE_UNIFORM = 0x0040;
const GPU_USAGE_STORAGE = 0x0080;
const GPU_MAP_READ = 0x0001;

function shaderModules(device: GpuDeviceLike, source: string) {
  const parts = source.split(/(?=^struct Mikiri\w+Params\s*\{)/m);
  const functions = new Map<string, number>();
  for (let i = 1; i < parts.length; ++i) {
    for (const match of parts[i].matchAll(/\bfn\s+(\w+)\s*\(/g)) functions.set(match[1], i);
  }
  const modules = new Map<number, unknown>();
  return (entry: string) => {
    const id = functions.get(entry) ?? 0;
    if (!modules.has(id)) {
      const code = id ? parts[0] + parts[id] : source;
      modules.set(id, device.createShaderModule({ code }));
    }
    return modules.get(id);
  };
}

async function checked<T>(device: GpuDeviceLike, submit: () => T | Promise<T>): Promise<T> {
  if (!device.pushErrorScope || !device.popErrorScope) return submit();
  device.pushErrorScope("internal");
  device.pushErrorScope("out-of-memory");
  device.pushErrorScope("validation");
  let work: T | Promise<T>;
  try {
    work = submit();
  } catch (error) {
    work = Promise.reject(error);
  }
  const [result, validation, memory, internal] = await Promise.allSettled([
    work, device.popErrorScope(), device.popErrorScope(), device.popErrorScope(),
  ]);
  if (memory.status === "rejected" || validation.status === "rejected" || internal.status === "rejected") {
    throw new Error("mikiri: could not verify WebGPU submission");
  }
  const error = memory.value ?? validation.value ?? internal.value;
  if (error) throw new Error(`mikiri: WebGPU submission failed: ${error.message}`);
  if (result.status === "rejected") throw result.reason;
  return result.value;
}

export function softmaxInplace(arr: Float32Array, offset: number, len: number): void {
  let maxV = -Infinity;
  for (let i = 0; i < len; i++) {
    if (arr[offset + i] > maxV) maxV = arr[offset + i];
  }
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[offset + i] - maxV);
    arr[offset + i] = e;
    sum += e;
  }
  const inv = sum > 0 ? 1 / sum : 0;
  for (let i = 0; i < len; i++) arr[offset + i] *= inv;
}

export function normalizeState(o: OutcomeManifest, value: Float32Array, temperature: Float32Array): void {
  for (let i = 0; i < temperature.length; i++) {
    softmaxInplace(value, i * o.value_bins, o.value_bins);
    temperature[i] = o.temperature_unit * Math.exp(temperature[i]);
  }
}

export interface ForwardOutput {
  frames: number;
  logits: Float32Array;
  probabilities: Float32Array;
  outcomeActionProbs: Float32Array | undefined;
  outcomeTileDanger: Float32Array | undefined;
  outcomeValueProbs: Float32Array | undefined;
  outcomeTemperature: Float32Array | undefined;
}

export interface MikiriComputeRing {
  position: number;
  validLength: number;
  reset(): void;
  clone(): MikiriComputeRing;
  destroy(): void;
}

export const logAlpha = Math.log(Math.fround(0.003));

export type ForwardSelection = "all" | "last" | "history";

export interface MikiriComputeBackend {
  readonly kind: "webgpu" | "wasm" | "reference";
  readonly manifest: MikiriManifest;
  createRing(): MikiriComputeRing;
  advance(
    ring: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    results?: ForwardSelection,
  ): Promise<ForwardOutput>;
  probe(
    parentRing: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    results?: ForwardSelection,
  ): Promise<ForwardOutput>;
  destroy(): void;
}

const history = Symbol("history");
const releasePlans = Symbol("releasePlans");

export class WebGpuRing implements MikiriComputeRing {
  public position = 0;
  public validLength = 0;
  public readonly kvBuffer: GpuBufferLike;
  private readonly device: GpuDeviceLike;
  private readonly byteSize: number;
  [history]: { valid: boolean; pending?: Promise<boolean> } = { valid: true };
  [releasePlans]?: (ring: WebGpuRing) => void;

  constructor(device: GpuDeviceLike, byteSize: number) {
    this.device = device;
    this.byteSize = byteSize;
    this.kvBuffer = device.createBuffer({
      size: Math.max(byteSize, 16),
      usage: GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC | GPU_USAGE_COPY_DST,
    });
  }

  public reset(): void {
    this[history] = { valid: true };
    this.position = 0;
    this.validLength = 0;
  }

  public clone(): WebGpuRing {
    if (!this[history].valid) throw new Error("mikiri: reset WebGPU ring after failed submission");
    const copy = new WebGpuRing(this.device, this.byteSize);
    copy[releasePlans] = this[releasePlans];
    copy[history].pending = this[history].pending;
    copy.position = this.position;
    copy.validLength = this.validLength;
    const enc = this.device.createCommandEncoder();
    enc.copyBufferToBuffer(this.kvBuffer, 0, copy.kvBuffer, 0, this.byteSize);
    this.device.queue.submit([enc.finish()]);
    return copy;
  }

  public destroy(): void {
    this[releasePlans]?.(this);
    this[releasePlans] = undefined;
    this.kvBuffer.destroy();
  }
}

export const REQUIRED_WGSL_ENTRY_POINTS = [
  "embed_and_rotate",
  "rmsnorm",
  "gemm_bf16",
  "gemm_f32",
  "temporal_qk_norm_rope_write",
  "temporal_gqa_attend",
  "temporal_ring_commit",
  "spatial_qk_norm",
  "spatial_mha_attend",
  "relu2_inplace",
  "swiglu_act",
  "residual_add",
  "readout_mask_softmax",
  "outcome_tile_danger_softmax",
  "extract_key_rows",
  "outcome_action_softmax",
  "outcome_q_prep",
] as const;

type Kernel = (typeof REQUIRED_WGSL_ENTRY_POINTS)[number] | "gemm_tall";
type Param = number | "position" | "validLength";

const GEMM_BIAS = 1;
const GEMM_RELU2 = 2;
const GEMM_RESIDUAL = 4;

function floatBits(value: number): number {
  return new Uint32Array(new Float32Array([value]).buffer)[0];
}

class ForwardPlan {
  readonly ring: WebGpuRing;
  readonly frames: number;
  readonly withOutcome: boolean;
  readonly byteSize: number;
  readonly outputFrames: number;
  private readonly device: GpuDeviceLike;
  private readonly owned: GpuBufferLike[];
  private readonly positions: number[] = [];
  private readonly lengths: number[] = [];
  private readonly steps: Array<{
    pipeline: GpuPipelineLike;
    group: unknown;
    x: number;
    y: number;
  }> = [];
  private readonly copies: Array<{ src: GpuBufferLike; bytes: number }> = [];
  private readonly inputs: Int32Array<ArrayBuffer>;
  private readonly masks: Uint32Array<ArrayBuffer>;
  private readonly inputBuffer: GpuBufferLike;
  private readonly maskBuffer: GpuBufferLike | null;
  private readonly maskStart: number;
  private readonly uniformBuffer: GpuBufferLike;
  private readonly params: Uint32Array<ArrayBuffer>;
  private readonly readback: GpuBufferLike | null;
  private readonly commitStart: number;
  private readonly ringCapacity: number;

  constructor(
    device: GpuDeviceLike, pipelines: Map<string, GpuPipelineLike>, weights: Map<string, GpuBufferLike>,
    zero: GpuBufferLike, red: GpuBufferLike, manifest: MikiriManifest, ring: WebGpuRing,
    frames: number, withOutcome: boolean, outputFrames: number, fused: boolean, owned: GpuBufferLike[],
  ) {
    this.device = device;
    this.owned = owned;
    this.ring = ring;
    this.frames = frames;
    this.withOutcome = withOutcome;
    this.outputFrames = outputFrames;
    const a = manifest.actor;
    const o = withOutcome && outputFrames ? manifest.outcome : null;
    const rows = frames * a.keys;
    const outputRows = outputFrames * a.keys;
    const first = frames - outputFrames;
    this.maskStart = first * a.actions;
    const tq = a.temporal_heads * a.temporal_head_dim;
    const tkv = a.temporal_kv_heads * a.temporal_head_dim;
    const sd = a.spatial_heads * a.spatial_head_dim;
    const ringCap = Math.max(1, a.window - 1);
    this.ringCapacity = ringCap;
    const width = Math.max(a.width, o?.width ?? 0);
    const rms = floatBits(a.rms_eps);
    const rope = floatBits(a.rope_base);
    const bf16 = manifest.matrix_dtype === "bf16";
    const weight = (name: string) => weights.get(name)!;
    const alloc = (elements: number) => this.buffer(Math.ceil(elements / 4) * 16,
      GPU_USAGE_STORAGE | GPU_USAGE_COPY_SRC | GPU_USAGE_COPY_DST);
    const groups = (n: number) => Math.ceil(n / 64);
    const queries = (n: number) => fused ? Math.min(n, 65535) : groups(n);
    const headsPerKV = a.temporal_heads / a.temporal_kv_heads;
    const temporalGroups = fused ? a.temporal_kv_heads * Math.ceil(headsPerKV / 2) : a.temporal_heads;

    const uniforms: number[] = [];
    const records: Array<{
      kernel: Kernel;
      bindings: (GpuBufferLike | null)[];
      offset: number;
      size: number;
      x: number;
      y: number;
    }> = [];
    const offsets = new Map<string, number>();
    const dispatch = (kernel: Kernel, args: Param[], bindings: (GpuBufferLike | null)[], x: number, y = 1) => {
      if (x > 65535 || y > 65535) throw new RangeError(`mikiri: ${kernel} exceeds WebGPU workgroup limit`);
      const key = args.join(",");
      let start = offsets.get(key);
      if (start === undefined) {
        start = uniforms.length;
        offsets.set(key, start);
        for (const arg of args) {
          if (arg === "position") this.positions.push(uniforms.length);
          if (arg === "validLength") this.lengths.push(uniforms.length);
          uniforms.push(typeof arg === "number" ? arg : 0);
        }
        while (uniforms.length % 64) uniforms.push(0);
      }
      records.push({ kernel, bindings, offset: start * 4, size: args.length * 4, x, y });
    };

    this.inputs = new Int32Array(rows * a.slots);
    this.masks = new Uint32Array(outputFrames * a.actions);
    this.inputBuffer = alloc(this.inputs.length);
    this.maskBuffer = outputFrames ? alloc(this.masks.length) : null;
    let actor = alloc(rows * a.width);
    const decoder = o ? alloc(outputRows * o.width) : null;
    const classes = o?.ending_classes ?? 1;
    const swiglu = o?.ffn_kind === "swiglu";
    const ot = o ? o.opponents * o.tile_danger_classes : 0;
    const norm = alloc(Math.max(rows * Math.max(a.width, sd, tq), outputRows * (o?.width ?? 0),
      outputFrames * a.tile_keys * Math.max(a.tile_families * classes, 2 * ot)));
    const qkv = alloc(Math.max(rows * Math.max(3 * sd, tq + 2 * tkv, a.ffn_width),
      outputRows * (o?.ffn_width ?? 0) * (swiglu ? 2 : 1), outputFrames * a.tile_keys * width));
    const q = alloc(Math.max(rows * Math.max(sd, tq), outputRows * (swiglu ? o.ffn_width : 0), outputFrames * width));
    const spatialK = alloc(Math.max(rows * sd, outputFrames * a.global_actions * classes));
    const attn = norm;
    const proj = fused ? null : alloc(rows * width);
    const temporalK = Array.from({ length: a.layers }, () => alloc(rows * tkv));
    const temporalV = Array.from({ length: a.layers }, () => alloc(rows * tkv));

    const embed = (role: string, dst: GpuBufferLike, dim: number, count: number) => {
      dispatch("embed_and_rotate",
        [count, a.keys, a.slots, dim, a.cell_vocab, floatBits(logAlpha), rope, frames - count],
        [this.inputBuffer, weight(role + ".embed.cell"), weight(role + ".embed.key"), dst],
        groups(dim / 2), count * a.keys);
    };
    const gemm = (src: GpuBufferLike, name: string, dst: GpuBufferLike, m: number, n: number, k: number, flags = 0) => {
      const w = weight(name + ".weight");
      const bias = flags & GEMM_BIAS ? weights.get(name + ".bias") : undefined;
      const bindings = bf16 ? [src, w, bias ?? zero, dst] : [src, null, bias ?? zero, dst, w];
      const tall = m >= 64 && m * n >= 65536 && pipelines.has("gemm_tall");
      const kernel = tall ? "gemm_tall" : bf16 ? "gemm_bf16" : "gemm_f32";
      dispatch(kernel, [m, n, k, bias ? flags : flags & ~GEMM_BIAS], bindings,
        Math.ceil(n / 16), Math.ceil(m / (tall ? 32 : 16)));
    };
    const operations = (count: number) => {
      const rows = count * a.keys;
      const normalize = (src: GpuBufferLike, dim: number, gain?: GpuBufferLike) => {
        dispatch("rmsnorm", [rows, dim, gain ? 1 : 0, rms], [src, gain ?? zero, norm], rows);
      };
      const residual = (src: GpuBufferLike, name: string, dst: GpuBufferLike, dim: number, k: number, flags = 0) => {
        if (proj) {
          gemm(src, name, proj, rows, dim, k, flags);
          dispatch("residual_add", [rows * dim, 0, 0, 0], [dst, proj], groups(rows * dim));
        } else {
          gemm(src, name, dst, rows, dim, k, flags | GEMM_RESIDUAL);
        }
      };
      const relu2 = (src: GpuBufferLike, name: string, dim: number, inner: number) => {
        normalize(src, dim);
        const ffn = qkv;
        gemm(norm, name + ".up", ffn, rows, inner, dim, fused ? GEMM_RELU2 : 0);
        if (!fused) dispatch("relu2_inplace", [rows * inner, 0, 0, 0], [ffn], groups(rows * inner));
        residual(ffn, name + ".down", src, dim, inner);
      };

      const spatialParams = (firstKV = 0) => [count, a.keys, a.spatial_heads, a.spatial_head_dim, rms, firstKV, 0, 0];
      const spatialAttend = (firstKV = 0) => {
        const keys = fused ? Math.ceil(a.keys / 4) : a.keys;
        dispatch("spatial_mha_attend", spatialParams(firstKV), [qkv, null, null, q, spatialK, attn],
          queries(count * keys * a.spatial_heads));
      };
      const spatial = (name: string) => {
        normalize(actor, a.width);
        gemm(norm, name + ".qkv", qkv, rows, 3 * sd, a.width);
        dispatch("spatial_qk_norm", spatialParams(), [qkv, weight(name + ".q_norm"), weight(name + ".k_norm"), q, spatialK],
          queries(rows * a.spatial_heads));
        spatialAttend();
        residual(attn, name + ".output", actor, a.width, sd);
      };
      const temporalAttend = (layer: number, firstQ = 0) => {
        dispatch("temporal_gqa_attend",
          [count, a.keys, a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim, a.window, ringCap,
            "position", "validLength", layer, frames - count, firstQ],
          [q, temporalK[layer], temporalV[layer], ring.kvBuffer, attn], queries(rows * temporalGroups));
      };
      return { normalize, residual, relu2, spatialAttend, spatial, temporalAttend };
    };

    const all = operations(frames);
    const result = first ? operations(outputFrames) : all;
    embed("actor", actor, a.width, frames);
    if (o && decoder) embed("outcome", decoder, o.width, outputFrames);
    for (let i = 0; i < a.layers; ++i) {
      const p = `actor.blocks.${i}.`;
      all.spatial(p + "pre_spatial");
      all.relu2(actor, p + "pre_ffn", a.width, a.ffn_width);
      all.normalize(actor, a.width);
      gemm(norm, p + "temporal.qkv", qkv, rows, tq + 2 * tkv, a.width);
      dispatch("temporal_qk_norm_rope_write",
        [frames, a.keys, a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim, ringCap,
          "position", i, 0, rms, rope, 0],
        [qkv, weight(p + "temporal.q_norm"), weight(p + "temporal.k_norm"), q, temporalK[i], temporalV[i], ring.kvBuffer],
        fused ? queries(rows * (a.temporal_heads + a.temporal_kv_heads)) : groups(rows));

      const last = i + 1 === a.layers;
      if (last && !outputFrames) break;
      const tail = last ? result : all;
      if (last && first) {
        const full = actor;
        actor = alloc(outputRows * a.width);
        dispatch("extract_key_rows", [1, rows, first * a.keys, outputRows, a.width, 0, 0, 0],
          [full, actor], groups(outputRows * a.width));
      }
      tail.temporalAttend(i, last ? first : 0);
      tail.residual(attn, p + "temporal.output", actor, a.width, tq);
      tail.relu2(actor, p + "mid_ffn", a.width, a.ffn_width);
      tail.spatial(p + "post_spatial");

      if (o && decoder) {
        const { normalize, temporalAttend, residual, spatialAttend, relu2 } = result;
        const d = `outcome.blocks.${i}.`;
        normalize(decoder, o.width);
        gemm(norm, d + "temporal.query", q, outputRows, tq, o.width);
        dispatch("outcome_q_prep",
          [outputFrames, a.keys, a.temporal_heads, a.temporal_head_dim, "position", o.qk_norm ? 1 : 0, 1, rms, rope, first, 0, 0],
          [q, o.qk_norm ? weight(d + "temporal.q_norm") : zero], queries(outputRows * a.temporal_heads));
        temporalAttend(i);
        residual(attn, d + "temporal.output", decoder, o.width, tq);
        normalize(decoder, o.width);
        gemm(norm, d + "spatial.query", q, outputRows, sd, o.width);
        if (o.qk_norm) {
          dispatch("outcome_q_prep",
            [outputFrames, a.keys, a.spatial_heads, a.spatial_head_dim, 0, 1, 0, rms, rope, 0, 0, 0],
            [q, weight(d + "spatial.q_norm")], queries(outputRows * a.spatial_heads));
        }
        spatialAttend(last ? 0 : first);
        residual(attn, d + "spatial.output", decoder, o.width, sd);
        if (swiglu) {
          const gate = qkv;
          const ffn = q;
          normalize(decoder, o.width);
          gemm(norm, d + "ffn.gate_value", gate, outputRows, 2 * o.ffn_width, o.width, GEMM_BIAS);
          dispatch("swiglu_act", [outputRows * o.ffn_width, o.ffn_width, 0, 0], [ffn, gate], groups(outputRows * o.ffn_width));
          residual(ffn, d + "ffn.output", decoder, o.width, o.ffn_width, GEMM_BIAS);
        } else {
          relu2(decoder, d + "ffn", o.width, o.ffn_width);
        }
      }
      tail.relu2(actor, p + "post_ffn", a.width, a.ffn_width);
    }

    if (outputFrames) {
      const tileRows = qkv;
      const state = q;
      const tile = norm;
      const global = spatialK;
      const readout = (role: string, src: GpuBufferLike, dim: number, n: number) => {
        result.normalize(src, dim, weight(role + ".output_norm"));
        dispatch("extract_key_rows", [outputFrames, a.keys, 0, a.tile_keys, dim, 0, 0, 0],
          [norm, tileRows], groups(outputFrames * a.tile_keys * dim));
        dispatch("extract_key_rows", [outputFrames, a.keys, a.keys - 1, 1, dim, 0, 0, 0],
          [norm, state], groups(outputFrames * dim));
        gemm(tileRows, role + ".readout.tile", tile, outputFrames * a.tile_keys, a.tile_families * n, dim, GEMM_BIAS);
        gemm(state, role + ".readout.global", global, outputFrames, a.global_actions * n, dim, GEMM_BIAS);
      };
      const output = (elements: number) => {
        const src = alloc(elements);
        this.copies.push({ src, bytes: elements * 4 });
        return src;
      };
      readout("actor", actor, a.width, 1);
      const logits = output(outputFrames * a.actions);
      const probabilities = output(outputFrames * a.actions);
      dispatch("readout_mask_softmax", [outputFrames, a.actions, a.tile_keys * a.tile_families, 0],
        [tile, global, this.maskBuffer, logits, probabilities], outputFrames);
      if (o && decoder) {
        readout("outcome", decoder, o.width, classes);
        const actions = output(outputFrames * a.actions * classes);
        dispatch("outcome_action_softmax", [outputFrames, a.actions, a.tile_keys * a.tile_families, classes],
          [tile, global, this.maskBuffer, actions], groups(outputFrames * a.actions));
        const danger = tile;
        const physical = manifest.riichi.physical_tiles;
        const tiles = output(outputFrames * physical * ot);
        gemm(tileRows, "outcome.tile_danger", danger, outputFrames * a.tile_keys, 2 * ot, o.width, GEMM_BIAS);
        dispatch("outcome_tile_danger_softmax",
          [outputFrames, a.tile_keys, manifest.riichi.red_tile_rows.length, o.opponents, o.tile_danger_classes, 0, 0, 0],
          [danger, red, tiles], groups(outputFrames * physical * o.opponents));
        gemm(state, "outcome.value", output(outputFrames * o.value_bins), outputFrames, o.value_bins, o.width, GEMM_BIAS);
        gemm(state, "outcome.temperature", output(outputFrames), outputFrames, 1, o.width, GEMM_BIAS);
      }
    }

    this.commitStart = records.length;
    for (let i = 0; i < a.layers; ++i) {
      dispatch("temporal_ring_commit",
        [frames, a.keys, a.temporal_kv_heads, a.temporal_head_dim, ringCap, "position", i, 0],
        [temporalK[i], temporalV[i], ring.kvBuffer], groups(Math.min(frames, ringCap) * a.keys * tkv));
    }
    this.params = new Uint32Array(uniforms);
    this.uniformBuffer = this.buffer(this.params.byteLength, GPU_USAGE_UNIFORM | GPU_USAGE_COPY_DST);
    this.readback = outputFrames
      ? this.buffer(this.copies.reduce((n, c) => n + c.bytes, 0), GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST)
      : null;
    this.byteSize = owned.reduce((total, buffer) => total + buffer.size, 0)
      + this.inputs.byteLength + this.masks.byteLength + this.params.byteLength;
    for (const { kernel, bindings, offset, size, x, y } of records) {
      const pipeline = pipelines.get(kernel)!;
      const entries = bindings.flatMap((buffer, i) => buffer ? [{ binding: i + 1, resource: { buffer } }] : []);
      const group = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.uniformBuffer, offset, size } }, ...entries],
      });
      this.steps.push({ pipeline, group, x, y });
    }
  }

  private buffer(bytes: number, usage: number): GpuBufferLike {
    const buffer = this.device.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage });
    this.owned.push(buffer);
    return buffer;
  }

  private submit(cells: Int16Array, masks: Uint8Array, writeRing: boolean, readback: GpuBufferLike | null): void {
    this.inputs.set(cells.length > this.inputs.length ? cells.subarray(0, this.inputs.length) : cells);
    for (const offset of this.positions) this.params[offset] = this.ring.position;
    for (const offset of this.lengths) this.params[offset] = this.ring.validLength;
    const queue = this.device.queue;
    queue.writeBuffer(this.inputBuffer, 0, this.inputs);
    if (this.maskBuffer) {
      this.masks.set(masks.length === this.masks.length ? masks :
        masks.subarray(this.maskStart, this.maskStart + this.masks.length));
      queue.writeBuffer(this.maskBuffer, 0, this.masks);
    }
    queue.writeBuffer(this.uniformBuffer, 0, this.params);
    const enc = this.device.createCommandEncoder();
    const pass = enc.beginComputePass();
    const count = writeRing ? this.steps.length : this.commitStart;
    for (let i = 0; i < count; ++i) {
      const { pipeline, group, x, y } = this.steps[i];
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, group);
      pass.dispatchWorkgroups(x, y, 1);
    }
    pass.end();
    let offset = 0;
    if (readback) {
      for (const copy of this.copies) {
        enc.copyBufferToBuffer(copy.src, 0, readback, offset, copy.bytes);
        offset += copy.bytes;
      }
    }
    queue.submit([enc.finish()]);
    if (writeRing) {
      this.ring.position += this.frames;
      this.ring.validLength = Math.min(this.ring.validLength + this.frames, this.ringCapacity);
    }
  }

  allocateResults(frames: number): Float32Array[] {
    return this.copies.map(({ bytes }) => new Float32Array((bytes / 4 / this.outputFrames) * frames));
  }

  async run(
    cells: Int16Array, masks: Uint8Array, writeRing: boolean,
    target?: Float32Array[], first = 0, extraReadback = false,
  ): Promise<Float32Array[]> {
    const readback = extraReadback && this.readback
      ? this.device.createBuffer({ size: this.readback.size, usage: GPU_USAGE_MAP_READ | GPU_USAGE_COPY_DST })
      : this.readback;
    try {
      this.submit(cells, masks, writeRing, readback);
      if (!readback) {
        await this.device.queue.onSubmittedWorkDone?.();
        return [new Float32Array(), new Float32Array()];
      }
      await readback.mapAsync(GPU_MAP_READ);
      try {
        const data = new Float32Array(readback.getMappedRange());
        const arrays = target ?? this.allocateResults(this.outputFrames);
        let start = 0;
        for (let i = 0; i < this.copies.length; ++i) {
          const count = this.copies[i].bytes / 4;
          arrays[i].set(data.subarray(start, start + count), first * (count / this.outputFrames));
          start += count;
        }
        return arrays;
      } finally {
        readback.unmap();
      }
    } finally {
      if (readback !== this.readback) readback?.destroy();
    }
  }

  destroy(): void {
    for (const buffer of this.owned) buffer.destroy();
  }
}

export class WebGpuMikiriBackend implements MikiriComputeBackend {
  public readonly kind = "webgpu" as const;
  public readonly manifest: MikiriManifest;

  private readonly device: GpuDeviceLike;
  private readonly pipelines = new Map<string, GpuPipelineLike>();
  private readonly weightBuffers = new Map<string, GpuBufferLike>();
  private readonly zeroBiasBuffer: GpuBufferLike;
  private readonly redRowsBuffer: GpuBufferLike;
  private readonly kvRingBytes: number;
  private readonly maxFrames: number;
  private readonly fused: boolean;
  private readonly idle: ForwardPlan[] = [];
  private destroyed = false;

  private readonly releaseRing = (ring: WebGpuRing) => {
    for (let i = this.idle.length - 1; i >= 0; --i) {
      if (this.idle[i].ring === ring) this.idle.splice(i, 1)[0].destroy();
    }
  };

  private constructor(device: GpuDeviceLike, pkg: ParsedMikiriPackage, wgslSource: string) {
    this.device = device;
    this.manifest = pkg.manifest;
    const declarations = wgslSource.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, " ");
    this.fused = /\bconst\s+GEMM_RESIDUAL\b/.test(declarations);

    const a = pkg.manifest.actor;
    const ringCap = Math.max(1, a.window - 1);
    this.kvRingBytes = a.layers * 2 * a.keys * a.temporal_kv_heads * ringCap * a.temporal_head_dim * 4;

    const o = pkg.manifest.outcome;
    const row = Math.max(a.width, a.ffn_width, a.slots, 3 * a.spatial_heads * a.spatial_head_dim,
      (a.temporal_heads + 2 * a.temporal_kv_heads) * a.temporal_head_dim,
      o?.width ?? 0, (o?.ffn_width ?? 0) * (o?.ffn_kind === "swiglu" ? 2 : 1));
    const perFrame = Math.max(a.keys * row, a.actions * (o?.ending_classes ?? 1));
    this.maxFrames = Math.max(1, Math.min(128, Math.floor(65535 * 64 / perFrame)));

    const moduleFor = shaderModules(device, wgslSource);
    const overrides = new Set(Array.from(declarations.matchAll(/\boverride\s+(\w+)/g), match => match[1]));
    const packed = overrides.has("GEMM_ALIGNED") &&
      Array.from(pkg.tensors.values()).every(t => t.shape.length !== 2 || t.shape[1] % 4 === 0);
    const alignment: Record<string, number> = packed ? { GEMM_ALIGNED: 1 } : {};
    const gemmKernel = pkg.manifest.matrix_dtype === "bf16" ? "gemm_bf16" : "gemm_f32";
    for (const ep of REQUIRED_WGSL_ENTRY_POINTS) {
      if ((ep === "gemm_bf16" || ep === "gemm_f32") && ep !== gemmKernel) continue;
      if (this.fused && (ep === "relu2_inplace" || ep === "residual_add")) continue;
      if (!o && ep.startsWith("outcome_")) continue;
      if (ep === "swiglu_act" && o?.ffn_kind !== "swiglu") continue;
      const constants: Record<string, number> = ep === gemmKernel ? alignment : {};
      if (ep === "spatial_mha_attend" || ep === "spatial_qk_norm") {
        if (overrides.has("ATTN_KEYS")) constants.ATTN_KEYS = a.keys;
        if (overrides.has("SPATIAL_DIM")) constants.SPATIAL_DIM = a.spatial_head_dim;
      }
      if (ep === "temporal_gqa_attend" || ep === "temporal_qk_norm_rope_write") {
        if (overrides.has("ATTN_KEYS")) constants.ATTN_KEYS = a.keys;
        if (overrides.has("TEMPORAL_DIM")) constants.TEMPORAL_DIM = a.temporal_head_dim;
      }
      this.pipelines.set(
        ep,
        device.createComputePipeline({
          layout: "auto", compute: { module: moduleFor(ep), entryPoint: ep, constants },
        }),
      );
    }
    if (overrides.has("GEMM_ROWS")) {
      this.pipelines.set("gemm_tall", device.createComputePipeline({
        layout: "auto",
        compute: { module: moduleFor(gemmKernel), entryPoint: gemmKernel, constants: { ...alignment, GEMM_ROWS: 32 } },
      }));
    }

    for (const [name, rec] of pkg.tensors.entries()) {
      this.weightBuffers.set(name, this.uploadTensor(rec));
    }
    this.zeroBiasBuffer = this.createAndWrite(new Float32Array(4), GPU_USAGE_STORAGE);
    const redRows = new Uint32Array(
      pkg.manifest.riichi.red_tile_rows.length > 0 ? pkg.manifest.riichi.red_tile_rows : [0],
    );
    this.redRowsBuffer = this.createAndWrite(redRows, GPU_USAGE_STORAGE);
  }

  public static async isSupported(): Promise<boolean> {
    try {
      await WebGpuMikiriBackend.requestAdapter();
      return true;
    } catch {
      return false;
    }
  }

  public static async requestAdapter(): Promise<GpuAdapterLike> {
    const nav = globalThis.navigator as { gpu?: { requestAdapter(): Promise<GpuAdapterLike | null> } } | undefined;
    if (!nav?.gpu) {
      throw new Error("mikiri: WebGPU is not available in this environment");
    }
    const adapter = await nav.gpu.requestAdapter();
    if (!adapter) {
      throw new Error("mikiri: failed to acquire WebGPU adapter");
    }
    return adapter;
  }

  public static async create(
    pkg: ParsedMikiriPackage,
    wgslSource: string,
    adapter?: GpuAdapterLike,
  ): Promise<WebGpuMikiriBackend> {
    const selected = adapter ?? await WebGpuMikiriBackend.requestAdapter();
    const device = await selected.requestDevice();
    try {
      return await checked(device, () => new WebGpuMikiriBackend(device, pkg, wgslSource));
    } catch (error) {
      device.destroy();
      throw error;
    }
  }

  private uploadTensor(rec: TensorRecord): GpuBufferLike {
    if (rec.byteLength % 4 === 0) return this.createAndWrite(rec.bytes, GPU_USAGE_STORAGE);
    const padded = new Uint8Array(Math.ceil(rec.byteLength / 4) * 4);
    padded.set(rec.bytes);
    return this.createAndWrite(padded, GPU_USAGE_STORAGE);
  }

  private createAndWrite(data: ArrayBufferView, usage: number): GpuBufferLike {
    const alignedSize = Math.max(16, Math.ceil(data.byteLength / 16) * 16);
    const buf = this.device.createBuffer({ size: alignedSize, usage: usage | GPU_USAGE_COPY_DST });
    this.device.queue.writeBuffer(buf, 0, data as BufferSource);
    return buf;
  }

  public createRing(): WebGpuRing {
    const ring = new WebGpuRing(this.device, this.kvRingBytes);
    ring[releasePlans] = this.releaseRing;
    return ring;
  }

  public async createSessionRing(): Promise<WebGpuRing> {
    let ring: WebGpuRing | undefined;
    try {
      return await checked(this.device, () => (ring = this.createRing()));
    } catch (error) {
      ring?.destroy();
      throw error;
    }
  }

  private makePlan(ring: WebGpuRing, frames: number, withOutcome: boolean, outputFrames = frames): ForwardPlan {
    const owned: GpuBufferLike[] = [];
    try {
      return new ForwardPlan(this.device, this.pipelines, this.weightBuffers, this.zeroBiasBuffer,
        this.redRowsBuffer, this.manifest, ring, frames, withOutcome, outputFrames, this.fused, owned);
    } catch (error) {
      for (const buffer of owned) buffer.destroy();
      throw error;
    }
  }

  private async runChunks(
    parent: WebGpuRing, cells: Int16Array, masks: Uint8Array, frames: number,
    write: boolean, withOutcome: boolean, outputFrames: number,
  ): Promise<Float32Array[]> {
    const a = this.manifest.actor;
    const stride = a.keys * a.slots;
    const ring = write ? parent : parent.clone();
    const step = this.maxFrames;
    const all = outputFrames === frames;
    const last = frames % step || (outputFrames === 1 ? step : 0);
    let full: ForwardPlan | undefined;
    let tail: ForwardPlan | undefined;
    try {
      full = this.makePlan(ring, step, all && withOutcome, all ? step : 0);
      if (last) tail = this.makePlan(ring, last, withOutcome, all ? last : outputFrames);
      const target = all ? full.allocateResults(frames) : undefined;
      const jobs: Promise<Float32Array[]>[] = [];
      for (let i = 0; i < frames; i += step) {
        const end = Math.min(frames, i + step);
        const plan = i === frames - last ? tail! : full;
        jobs.push(plan.run(cells.subarray(i * stride, end * stride),
          masks.subarray(i * a.actions, end * a.actions), true, target, all ? i : 0, i > 0 && plan === full));
      }
      const results = await Promise.all(jobs);
      return target ?? results[results.length - 1];
    } finally {
      full?.destroy();
      tail?.destroy();
      if (!write) ring.destroy();
    }
  }

  private async runCore(
    ring: WebGpuRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    writeRing: boolean,
    withOutcome: boolean,
    selection: ForwardSelection,
  ): Promise<ForwardOutput> {
    const a = this.manifest.actor;
    if (withOutcome && !this.manifest.outcome) {
      throw new Error("mikiri: model does not include an outcome decoder");
    }
    if (!Number.isSafeInteger(frames) || frames <= 0) {
      throw new Error("mikiri: frames must be positive");
    }
    if (cells.length < frames * a.keys * a.slots || legalMasks.length < frames * a.actions) {
      throw new RangeError("mikiri: undersized cells or legal masks");
    }
    const outputFrames = !this.fused || selection === "all" ? frames
      : selection === "last" ? 1 : 0;
    const status = ring[history];
    if (!status.valid) throw new Error("mikiri: reset WebGPU ring after failed submission");
    const { position, validLength } = ring;
    const prior = status.pending;
    const work = frames > this.maxFrames
      ? checked(this.device, () => this.runChunks(ring, cells, legalMasks, frames, writeRing,
        withOutcome && !!outputFrames, outputFrames))
      : this.runPlan(ring, cells, legalMasks, frames, writeRing, withOutcome && !!outputFrames, outputFrames);
    const output = prior ? Promise.allSettled([prior, work]).then(([ok, data]) => {
      if (ok.status === "rejected" || !ok.value) {
        throw new Error("mikiri: previous WebGPU write failed");
      }
      if (data.status === "rejected") throw data.reason;
      return data.value;
    }) : work;
    const pending = writeRing ? output.then(() => true, () => false) : undefined;
    if (pending) status.pending = pending;
    let results: Float32Array[];
    try {
      results = await output;
    } catch (error) {
      if (writeRing && status === ring[history] && ring.position !== position) {
        status.valid = false;
        if (ring.position === position + frames) {
          ring.position = position;
          ring.validLength = validLength;
        }
      }
      throw error;
    } finally {
      if (pending && status.pending === pending) status.pending = undefined;
    }
    const [logits, probabilities, outcomeActionProbs, outcomeTileDanger, outcomeValueProbs, outcomeTemperature] = results;
    if (withOutcome && outputFrames) normalizeState(this.manifest.outcome!, outcomeValueProbs, outcomeTemperature);
    return { frames: outputFrames, logits, probabilities, outcomeActionProbs, outcomeTileDanger, outcomeValueProbs, outcomeTemperature };
  }

  private async runPlan(
    ring: WebGpuRing, cells: Int16Array, masks: Uint8Array, frames: number,
    write: boolean, withOutcome: boolean, outputFrames: number,
  ): Promise<Float32Array[]> {
    const matches = (p: ForwardPlan) => p.ring === ring && p.frames === frames
      && p.withOutcome === withOutcome && p.outputFrames === outputFrames;
    const index = this.idle.findIndex(matches);
    let plan = index < 0 ? undefined : this.idle.splice(index, 1)[0];
    let success = false;
    try {
      const results = await checked(this.device, () => {
        plan ??= this.makePlan(ring, frames, withOutcome, outputFrames);
        return plan.run(cells, masks, write);
      });
      success = true;
      return results;
    } finally {
      if (success && plan && !this.destroyed && ring[releasePlans] === this.releaseRing && !this.idle.some(matches)) {
        this.idle.unshift(plan);
        let bytes = this.idle.reduce((sum, p) => sum + p.byteSize, 0);
        while (this.idle.length > 4 || (this.idle.length > 1 && bytes > 16 * 1024 * 1024)) {
          const old = this.idle.pop()!;
          bytes -= old.byteSize;
          old.destroy();
        }
      } else plan?.destroy();
    }
  }

  public async advance(
    ring: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    results: ForwardSelection = "all",
  ): Promise<ForwardOutput> {
    return this.runCore(ring as WebGpuRing, cells, legalMasks, frames, true, withOutcome, results);
  }

  public async probe(
    parentRing: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    results: ForwardSelection = "all",
  ): Promise<ForwardOutput> {
    return this.runCore(parentRing as WebGpuRing, cells, legalMasks, frames, false, withOutcome, results);
  }

  public destroy(): void {
    this.destroyed = true;
    for (const plan of this.idle) plan.destroy();
    this.idle.length = 0;
    for (const buf of this.weightBuffers.values()) buf.destroy();
    this.weightBuffers.clear();
    this.zeroBiasBuffer.destroy();
    this.redRowsBuffer.destroy();
    this.device.destroy();
  }
}
