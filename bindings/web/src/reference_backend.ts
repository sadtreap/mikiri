/**
 * Zero-dependency pure-TypeScript reference compute backend for `mikiri_v1`.
 *
 * Implements the exact same `MikiriComputeBackend` contract as WebGPU and WASM
 * (including Outcome Decoder `swiglu` & `relu2` variants, sliding-window Ring KV
 * wraparound, and read-only `probe`), enabling full end-to-end JS/TS numerical
 * parity testing in Node 22 without requiring a browser GPU or Emscripten binary.
 */

import {
  type MikiriManifest,
  type ParsedMikiriPackage,
  decodeTensorF32,
} from "./safetensors.ts";
import { normalizeState, softmaxInplace, logAlpha, type ForwardOutput, type ForwardSelection, type MikiriComputeBackend, type MikiriComputeRing } from "./webgpu_backend.ts";

const MASKED_LOGIT = -1.0e30;
const _bf16F32 = new Float32Array(1);
const _bf16U32 = new Uint32Array(_bf16F32.buffer);

function roundBf16Scalar(v: number): number {
  _bf16F32[0] = v;
  const u = _bf16U32[0];
  const bias = 0x7fff + ((u >>> 16) & 1);
  _bf16U32[0] = (u + bias) & 0xffff0000;
  return _bf16F32[0];
}

function rmsNormInplace(x: Float32Array, offset: number, dim: number, eps: number, weight?: Float32Array): void {
  let sq = 0;
  for (let i = 0; i < dim; i++) {
    const v = x[offset + i];
    sq += v * v;
  }
  const inv = 1 / Math.sqrt(sq / dim + eps);
  if (weight) {
    for (let i = 0; i < dim; i++) x[offset + i] = x[offset + i] * inv * weight[i];
  } else {
    for (let i = 0; i < dim; i++) x[offset + i] *= inv;
  }
}

function rmsNormCopy(
  src: Float32Array,
  dst: Float32Array,
  rows: number,
  dim: number,
  eps: number,
  weight?: Float32Array,
): void {
  for (let r = 0; r < rows; r++) {
    const off = r * dim;
    let sq = 0;
    for (let i = 0; i < dim; i++) {
      const v = src[off + i];
      sq += v * v;
    }
    const inv = 1 / Math.sqrt(sq / dim + eps);
    if (weight) {
      for (let i = 0; i < dim; i++) dst[off + i] = src[off + i] * inv * weight[i];
    } else {
      for (let i = 0; i < dim; i++) dst[off + i] = src[off + i] * inv;
    }
  }
}

function rotateHalfSplit(
  buf: Float32Array,
  offset: number,
  dim: number,
  rotations: Float64Array,
  base = 0,
): void {
  const half = dim >>> 1;
  for (let j = 0; j < half; j++) {
    const c = rotations[base + j];
    const s = rotations[base + half + j];
    const x0 = buf[offset + j];
    const x1 = buf[offset + half + j];
    buf[offset + j] = x0 * c - x1 * s;
    buf[offset + half + j] = x1 * c + x0 * s;
  }
}

function rotationTable(invFreq: Float32Array, first: number, frames = 1): Float64Array {
  const half = invFreq.length;
  const table = new Float64Array(2 * frames * half);
  for (let f = 0; f < frames; f++) {
    const base = 2 * f * half;
    for (let j = 0; j < half; j++) {
      const angle = (first + f) * invFreq[j];
      table[base + j] = Math.cos(angle);
      table[base + half + j] = Math.sin(angle);
    }
  }
  return table;
}

function buildInvFreq(dim: number, ropeBase: number): Float32Array {
  const half = dim >>> 1;
  const out = new Float32Array(half);
  for (let j = 0; j < half; j++) {
    out[j] = 1 / Math.pow(ropeBase, j / half);
  }
  return out;
}

function matmulT(
  a: Float32Array,
  b: Float32Array,
  m: number,
  n: number,
  k: number,
  bias?: Float32Array,
): Float32Array {
  const out = new Float32Array(m * n);
  let r = 0;
  for (; r <= m - 3; r += 3) {
    const aOff = r * k;
    const cOff = r * n;
    let c = 0;
    for (; c <= n - 3; c += 3) {
      const bOff = c * k;
      let s00 = bias ? bias[c] : 0, s01 = bias ? bias[c + 1] : 0, s02 = bias ? bias[c + 2] : 0;
      let s10 = s00, s11 = s01, s12 = s02;
      let s20 = s00, s21 = s01, s22 = s02;
      for (let i = 0; i < k; i++) {
        const a0 = a[aOff + i], a1 = a[aOff + i + k], a2 = a[aOff + i + 2 * k];
        const b0 = b[bOff + i], b1 = b[bOff + i + k], b2 = b[bOff + i + 2 * k];
        s00 += a0 * b0;
        s01 += a0 * b1;
        s02 += a0 * b2;
        s10 += a1 * b0;
        s11 += a1 * b1;
        s12 += a1 * b2;
        s20 += a2 * b0;
        s21 += a2 * b1;
        s22 += a2 * b2;
      }
      out[cOff + c] = s00;
      out[cOff + c + 1] = s01;
      out[cOff + c + 2] = s02;
      out[cOff + c + n] = s10;
      out[cOff + c + n + 1] = s11;
      out[cOff + c + n + 2] = s12;
      out[cOff + c + 2 * n] = s20;
      out[cOff + c + 2 * n + 1] = s21;
      out[cOff + c + 2 * n + 2] = s22;
    }
    for (; c < n; ++c) {
      for (let j = 0; j < 3; j++) {
        let acc = bias ? bias[c] : 0;
        for (let i = 0; i < k; i++) acc += a[aOff + j * k + i] * b[c * k + i];
        out[cOff + j * n + c] = acc;
      }
    }
  }
  for (; r < m; r++) {
    const aOff = r * k;
    const cOff = r * n;
    for (let c = 0; c < n; c++) {
      const bOff = c * k;
      let acc = bias ? bias[c] : 0;
      for (let i = 0; i < k; i++) {
        acc += a[aOff + i] * b[bOff + i];
      }
      out[cOff + c] = acc;
    }
  }
  return out;
}

export class ReferenceRing implements MikiriComputeRing {
  public position = 0;
  public validLength = 0;
  public readonly kRing: Float32Array;
  public readonly vRing: Float32Array;

  constructor(numel: number) {
    this.kRing = new Float32Array(numel);
    this.vRing = new Float32Array(numel);
  }

  public reset(): void {
    this.position = 0;
    this.validLength = 0;
    this.kRing.fill(0);
    this.vRing.fill(0);
  }

  public clone(): ReferenceRing {
    const copy = new ReferenceRing(this.kRing.length);
    copy.position = this.position;
    copy.validLength = this.validLength;
    copy.kRing.set(this.kRing);
    copy.vRing.set(this.vRing);
    return copy;
  }

  public destroy(): void {
    // GC-managed typed arrays.
  }
}

export class ReferenceMikiriBackend implements MikiriComputeBackend {
  public readonly kind = "reference" as const;
  public readonly manifest: MikiriManifest;
  private readonly weights = new Map<string, Float32Array>();
  private readonly entryRotation: Float64Array;
  private readonly ropeInv: Float32Array;
  private readonly outcomeEntryRotation: Float64Array | null;
  private readonly ringNumel: number;

  constructor(pkg: ParsedMikiriPackage) {
    this.manifest = pkg.manifest;
    for (const [name, rec] of pkg.tensors.entries()) {
      this.weights.set(name, decodeTensorF32(rec));
    }
    const a = pkg.manifest.actor;
    this.entryRotation = rotationTable(buildInvFreq(a.width, a.rope_base), logAlpha);
    this.ropeInv = buildInvFreq(a.temporal_head_dim, a.rope_base);
    this.outcomeEntryRotation = pkg.manifest.outcome
      ? rotationTable(buildInvFreq(pkg.manifest.outcome.width, a.rope_base), logAlpha)
      : null;
    const ringCap = Math.max(1, a.window - 1);
    this.ringNumel = a.layers * a.keys * a.temporal_kv_heads * ringCap * a.temporal_head_dim;
  }

  public createRing(): ReferenceRing {
    return new ReferenceRing(this.ringNumel);
  }

  private run(
    ring: ReferenceRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    writeRing: boolean,
    withOutcome: boolean,
    selection: ForwardSelection,
  ): ForwardOutput {
    const a = this.manifest.actor;
    if (withOutcome && !this.manifest.outcome) {
      throw new Error("mikiri: model does not include an outcome decoder");
    }
    const outputFrames = selection === "all" ? frames : selection === "last" ? 1 : 0;
    const first = frames - outputFrames;
    const outputRows = outputFrames * a.keys;
    let rows = frames * a.keys;
    const tq = a.temporal_heads * a.temporal_head_dim;
    const tkv = a.temporal_kv_heads * a.temporal_head_dim;
    const sd = a.spatial_heads * a.spatial_head_dim;
    const group = a.temporal_heads / a.temporal_kv_heads;
    const ringCap = Math.max(1, a.window - 1);
    const layerKvStride = a.keys * a.temporal_kv_heads * ringCap * a.temporal_head_dim;

    const rotations = rotationTable(this.ropeInv, ring.position, frames);

    // 1. Embed actor input.
    let x = new Float32Array(rows * a.width);
    const cellEmb = this.weights.get("actor.embed.cell")!;
    const keyEmb = this.weights.get("actor.embed.key")!;
    for (let f = 0; f < frames; f++) {
      for (let k = 0; k < a.keys; k++) {
        const row = f * a.keys + k;
        const dst = row * a.width;
        const kOff = k * a.width;
        for (let d = 0; d < a.width; d++) x[dst + d] = keyEmb[kOff + d];
        const sOff = row * a.slots;
        for (let s = 0; s < a.slots; s++) {
          const cid = cells[sOff + s];
          if (cid >= 0) {
            if (cid >= a.cell_vocab) throw new Error(`mikiri: cell id ${cid} out of range`);
            const cOff = cid * a.width;
            for (let d = 0; d < a.width; d++) x[dst + d] += cellEmb[cOff + d];
          }
        }
        rotateHalfSplit(x, dst, a.width, this.entryRotation);
      }
    }

    const normBuf = new Float32Array(rows * a.width);
    const tapTemporalK: Float32Array[] = [];
    const tapTemporalV: Float32Array[] = [];
    const tapSpatialK: Float32Array[] = [];
    const tapSpatialV: Float32Array[] = [];

    const runSpatialSublayer = (prefix: string): { sk: Float32Array; sv: Float32Array } => {
      rmsNormCopy(x, normBuf, rows, a.width, a.rms_eps);
      const sqkv = matmulT(normBuf, this.weights.get(`${prefix}.qkv.weight`)!, rows, 3 * sd, a.width);
      const sqNorm = this.weights.get(`${prefix}.q_norm`)!;
      const skNorm = this.weights.get(`${prefix}.k_norm`)!;
      const sq = new Float32Array(rows * sd);
      const sk = new Float32Array(rows * sd);
      const sv = new Float32Array(rows * sd);
      for (let row = 0; row < rows; row++) {
        const base = row * 3 * sd;
        sq.set(sqkv.subarray(base, base + sd), row * sd);
        sk.set(sqkv.subarray(base + sd, base + 2 * sd), row * sd);
        sv.set(sqkv.subarray(base + 2 * sd, base + 3 * sd), row * sd);
        for (let h = 0; h < a.spatial_heads; h++) {
          const dst = row * sd + h * a.spatial_head_dim;
          rmsNormInplace(sq, dst, a.spatial_head_dim, a.rms_eps, sqNorm);
          rmsNormInplace(sk, dst, a.spatial_head_dim, a.rms_eps, skNorm);
        }
      }
      const sAttn = this.attendSpatial(sq, sk, sv, rows / a.keys, a.keys, a.spatial_heads, a.spatial_head_dim);
      const sOut = matmulT(sAttn, this.weights.get(`${prefix}.output.weight`)!, rows, a.width, sd);
      for (let i = 0; i < x.length; i++) x[i] += sOut[i];
      return { sk, sv };
    };

    const runRelu2Ffn = (prefix: string): void => {
      rmsNormCopy(x, normBuf, rows, a.width, a.rms_eps);
      const hUp = matmulT(normBuf, this.weights.get(`${prefix}.up.weight`)!, rows, a.ffn_width, a.width);
      for (let i = 0; i < hUp.length; i++) {
        const v = hUp[i] > 0 ? hUp[i] : 0;
        hUp[i] = v * v;
      }
      const fOut = matmulT(hUp, this.weights.get(`${prefix}.down.weight`)!, rows, a.width, a.ffn_width);
      for (let i = 0; i < x.length; i++) x[i] += fOut[i];
    };

    for (let layer = 0; layer < a.layers; layer++) {
      const p = `actor.blocks.${layer}.`;

      // 1. Pre-temporal Spatial MHA + Pre-FFN
      runSpatialSublayer(`${p}pre_spatial`);
      runRelu2Ffn(`${p}pre_ffn`);

      // 2. Temporal GQA
      rmsNormCopy(x, normBuf, rows, a.width, a.rms_eps);
      const qkv = matmulT(normBuf, this.weights.get(`${p}temporal.qkv.weight`)!, rows, tq + 2 * tkv, a.width);
      const qNorm = this.weights.get(`${p}temporal.q_norm`)!;
      const kNorm = this.weights.get(`${p}temporal.k_norm`)!;
      const firstQuery = layer + 1 === a.layers ? first : 0;
      const qArr = new Float32Array((frames - firstQuery) * a.keys * tq);
      const kNew = new Float32Array(rows * tkv);
      const vNew = new Float32Array(rows * tkv);

      for (let f = 0; f < frames; f++) {
        const angleOffset = f * a.temporal_head_dim;
        for (let k = 0; k < a.keys; k++) {
          const row = f * a.keys + k;
          const base = row * (tq + 2 * tkv);
          if (f >= firstQuery) {
            const start = (row - firstQuery * a.keys) * tq;
            qArr.set(qkv.subarray(base, base + tq), start);
            for (let h = 0; h < a.temporal_heads; h++) {
              const dst = start + h * a.temporal_head_dim;
              rmsNormInplace(qArr, dst, a.temporal_head_dim, a.rms_eps, qNorm);
              rotateHalfSplit(qArr, dst, a.temporal_head_dim, rotations, angleOffset);
            }
          }
          kNew.set(qkv.subarray(base + tq, base + tq + tkv), row * tkv);
          vNew.set(qkv.subarray(base + tq + tkv, base + tq + 2 * tkv), row * tkv);
          for (let h = 0; h < a.temporal_kv_heads; h++) {
            const dst = row * tkv + h * a.temporal_head_dim;
            rmsNormInplace(kNew, dst, a.temporal_head_dim, a.rms_eps, kNorm);
            rotateHalfSplit(kNew, dst, a.temporal_head_dim, rotations, angleOffset);
          }
        }
      }

      // Use the ring precision for fresh rows, including decoder taps.
      if (this.manifest.matrix_dtype === "bf16") {
        for (let d = 0; d < kNew.length; d++) {
          kNew[d] = roundBf16Scalar(kNew[d]);
          vNew[d] = roundBf16Scalar(vNew[d]);
        }
      }
      if (writeRing || withOutcome) {
        tapTemporalK.push(kNew);
        tapTemporalV.push(vNew);
      }
      if (firstQuery) {
        rows = outputRows;
        if (!rows) break;
        x = x.subarray(firstQuery * a.keys * a.width);
      }
      const tAttn = this.attendTemporal(
        qArr, kNew, vNew, ring, layer, frames - firstQuery, a.keys, a.temporal_heads,
        a.temporal_kv_heads, a.temporal_head_dim, a.window, ringCap, layerKvStride, group, firstQuery,
      );
      const tOut = matmulT(tAttn, this.weights.get(`${p}temporal.output.weight`)!, rows, a.width, tq);
      for (let i = 0; i < x.length; i++) x[i] += tOut[i];

      // 3. Mid-FFN + Post-temporal Spatial MHA (tapped for Outcome Decoder) + Post-FFN
      runRelu2Ffn(`${p}mid_ffn`);
      const { sk, sv } = runSpatialSublayer(`${p}post_spatial`);
      runRelu2Ffn(`${p}post_ffn`);

      if (withOutcome && outputRows) {
        const start = (rows - outputRows) * sd;
        tapSpatialK.push(start ? sk.slice(start) : sk);
        tapSpatialV.push(start ? sv.slice(start) : sv);
      }
    }

    // Readout
    if (first) legalMasks = legalMasks.subarray(first * a.actions);
    rmsNormCopy(x, normBuf, rows, a.width, a.rms_eps, this.weights.get("actor.output_norm")!);
    const tileRows = new Float32Array(outputFrames * a.tile_keys * a.width);
    const regRows = new Float32Array(outputFrames * a.width);
    for (let f = 0; f < outputFrames; f++) {
      tileRows.set(
        normBuf.subarray(f * a.keys * a.width, (f * a.keys + a.tile_keys) * a.width),
        f * a.tile_keys * a.width,
      );
      regRows.set(
        normBuf.subarray((f * a.keys + (a.keys - 1)) * a.width, (f * a.keys + a.keys) * a.width),
        f * a.width,
      );
    }
    const tLogits = matmulT(
      tileRows,
      this.weights.get("actor.readout.tile.weight")!,
      outputFrames * a.tile_keys,
      a.tile_families,
      a.width,
      this.weights.get("actor.readout.tile.bias")!,
    );
    const gLogits = matmulT(
      regRows,
      this.weights.get("actor.readout.global.weight")!,
      outputFrames,
      a.global_actions,
      a.width,
      this.weights.get("actor.readout.global.bias")!,
    );

    const logits = new Float32Array(outputFrames * a.actions);
    const probabilities = new Float32Array(outputFrames * a.actions);
    const ta = a.tile_keys * a.tile_families;
    for (let f = 0; f < outputFrames; f++) {
      const dst = f * a.actions;
      let maxV = -Infinity;
      for (let act = 0; act < a.actions; act++) {
        const raw = act < ta ? tLogits[f * ta + act] : gLogits[f * a.global_actions + (act - ta)];
        const masked = legalMasks[dst + act] ? raw : MASKED_LOGIT;
        logits[dst + act] = masked;
        if (masked > maxV) maxV = masked;
      }
      let sum = 0;
      for (let act = 0; act < a.actions; act++) {
        const e = legalMasks[dst + act] ? Math.exp(logits[dst + act] - maxV) : 0;
        probabilities[dst + act] = e;
        sum += e;
      }
      const inv = sum > 0 ? 1 / sum : 0;
      for (let act = 0; act < a.actions; act++) probabilities[dst + act] *= inv;
    }

    let outcomeActionProbs: Float32Array | undefined;
    let outcomeTileDanger: Float32Array | undefined;
    let outcomeValueProbs: Float32Array | undefined;
    let outcomeTemperature: Float32Array | undefined;
    if (outputFrames && withOutcome && this.manifest.outcome) {
      const oRes = this.runOutcomeDecoder(
        cells.subarray(first * a.keys * a.slots), legalMasks, outputFrames,
        rotations.subarray(first * a.temporal_head_dim), ring, tapTemporalK, tapTemporalV, tapSpatialK, tapSpatialV, first,
      );
      outcomeActionProbs = oRes.actionProbs;
      outcomeTileDanger = oRes.tileDanger;
      outcomeValueProbs = oRes.valueProbs;
      outcomeTemperature = oRes.temperature;
    }

    // Atomic commit after forward completes cleanly.
    if (writeRing) {
      for (let layer = 0; layer < a.layers; layer++) {
        const kNew = tapTemporalK[layer];
        const vNew = tapTemporalV[layer];
        for (let f = Math.max(0, frames - ringCap); f < frames; f++) {
          const slot = (ring.position + f) % ringCap;
          for (let k = 0; k < a.keys; k++) {
            const row = f * a.keys + k;
            for (let h = 0; h < a.temporal_kv_heads; h++) {
              const src = (row * a.temporal_kv_heads + h) * a.temporal_head_dim;
              const kvLine = k * a.temporal_kv_heads + h;
              const dst = layer * layerKvStride + (kvLine * ringCap + slot) * a.temporal_head_dim;
              ring.kRing.set(kNew.subarray(src, src + a.temporal_head_dim), dst);
              ring.vRing.set(vNew.subarray(src, src + a.temporal_head_dim), dst);
            }
          }
        }
      }
      ring.position += frames;
      ring.validLength = Math.min(ring.validLength + frames, ringCap);
    }

    return { frames: outputFrames, logits, probabilities, outcomeActionProbs, outcomeTileDanger, outcomeValueProbs, outcomeTemperature };
  }

  private attendTemporal(
    qArr: Float32Array,
    kNew: Float32Array,
    vNew: Float32Array,
    ring: ReferenceRing,
    layer: number,
    frames: number,
    keys: number,
    hQ: number,
    hKv: number,
    d: number,
    window: number,
    ringCap: number,
    layerKvStride: number,
    group: number,
    firstFrame: number,
  ): Float32Array {
    const out = new Float32Array(frames * keys * hQ * d);
    const scale = 1 / Math.sqrt(d);
    const scores = new Float32Array(window);

    for (let f = 0; f < frames; f++) {
      const curPos = ring.position + firstFrame + f;
      const attendLen = Math.min(ring.validLength + firstFrame + f + 1, window);
      const startPos = curPos + 1 - attendLen;
      for (let k = 0; k < keys; k++) {
        const row = f * keys + k;
        for (let h = 0; h < hQ; h++) {
          const kvH = Math.floor(h / group);
          const kvLine = k * hKv + kvH;
          const qOff = (row * hQ + h) * d;
          let maxS = -Infinity;
          for (let s = 0; s < attendLen; s++) {
            const p = startPos + s;
            let dot = 0;
            if (p >= ring.position) {
              const cf = p - ring.position;
              const kOff = ((cf * keys + k) * hKv + kvH) * d;
              for (let i = 0; i < d; i++) dot += qArr[qOff + i] * kNew[kOff + i];
            } else {
              const slot = p % ringCap;
              const rkOff = layer * layerKvStride + (kvLine * ringCap + slot) * d;
              for (let i = 0; i < d; i++) dot += qArr[qOff + i] * ring.kRing[rkOff + i];
            }
            const sc = dot * scale;
            scores[s] = sc;
            if (sc > maxS) maxS = sc;
          }
          let sum = 0;
          for (let s = 0; s < attendLen; s++) {
            scores[s] = Math.exp(scores[s] - maxS);
            sum += scores[s];
          }
          const inv = 1 / sum;
          const oOff = qOff;
          for (let s = 0; s < attendLen; s++) {
            const w = scores[s] * inv;
            const p = startPos + s;
            if (p >= ring.position) {
              const cf = p - ring.position;
              const vOff = ((cf * keys + k) * hKv + kvH) * d;
              for (let i = 0; i < d; i++) out[oOff + i] += w * vNew[vOff + i];
            } else {
              const slot = p % ringCap;
              const rvOff = layer * layerKvStride + (kvLine * ringCap + slot) * d;
              for (let i = 0; i < d; i++) out[oOff + i] += w * ring.vRing[rvOff + i];
            }
          }
        }
      }
    }
    return out;
  }

  private attendSpatial(
    sq: Float32Array,
    sk: Float32Array,
    sv: Float32Array,
    frames: number,
    keys: number,
    heads: number,
    d: number,
  ): Float32Array {
    const out = new Float32Array(frames * keys * heads * d);
    const scale = 1 / Math.sqrt(d);
    const scores = new Float32Array(keys);
    for (let f = 0; f < frames; f++) {
      for (let h = 0; h < heads; h++) {
        for (let kq = 0; kq < keys; kq++) {
          const qOff = ((f * keys + kq) * heads + h) * d;
          let maxS = -Infinity;
          for (let kk = 0; kk < keys; kk++) {
            const kOff = ((f * keys + kk) * heads + h) * d;
            let dot = 0;
            for (let i = 0; i < d; i++) dot += sq[qOff + i] * sk[kOff + i];
            const sc = dot * scale;
            scores[kk] = sc;
            if (sc > maxS) maxS = sc;
          }
          let sum = 0;
          for (let kk = 0; kk < keys; kk++) {
            scores[kk] = Math.exp(scores[kk] - maxS);
            sum += scores[kk];
          }
          const inv = 1 / sum;
          for (let kk = 0; kk < keys; kk++) {
            const w = scores[kk] * inv;
            const vOff = ((f * keys + kk) * heads + h) * d;
            for (let i = 0; i < d; i++) out[qOff + i] += w * sv[vOff + i];
          }
        }
      }
    }
    return out;
  }

  private runOutcomeDecoder(
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    rotations: Float64Array,
    ring: ReferenceRing,
    tapTemporalK: Float32Array[],
    tapTemporalV: Float32Array[],
    tapSpatialK: Float32Array[],
    tapSpatialV: Float32Array[],
    firstFrame: number,
  ): { actionProbs: Float32Array; tileDanger: Float32Array; valueProbs: Float32Array; temperature: Float32Array } {
    const a = this.manifest.actor;
    const o = this.manifest.outcome!;
    const rows = frames * a.keys;
    const tq = a.temporal_heads * a.temporal_head_dim;
    const sd = a.spatial_heads * a.spatial_head_dim;
    const group = a.temporal_heads / a.temporal_kv_heads;
    const ringCap = Math.max(1, a.window - 1);
    const layerKvStride = a.keys * a.temporal_kv_heads * ringCap * a.temporal_head_dim;

    const x = new Float32Array(rows * o.width);
    const cellEmb = this.weights.get("outcome.embed.cell")!;
    const keyEmb = this.weights.get("outcome.embed.key")!;
    for (let f = 0; f < frames; f++) {
      for (let k = 0; k < a.keys; k++) {
        const row = f * a.keys + k;
        const dst = row * o.width;
        const kOff = k * o.width;
        for (let d = 0; d < o.width; d++) x[dst + d] = keyEmb[kOff + d];
        const sOff = row * a.slots;
        for (let s = 0; s < a.slots; s++) {
          const cid = cells[sOff + s];
          if (cid >= 0) {
            const cOff = cid * o.width;
            for (let d = 0; d < o.width; d++) x[dst + d] += cellEmb[cOff + d];
          }
        }
        rotateHalfSplit(x, dst, o.width, this.outcomeEntryRotation!);
      }
    }

    const normBuf = new Float32Array(rows * o.width);
    for (let layer = 0; layer < a.layers; layer++) {
      const p = `outcome.blocks.${layer}.`;
      rmsNormCopy(x, normBuf, rows, o.width, a.rms_eps);
      const qArr = matmulT(normBuf, this.weights.get(`${p}temporal.query.weight`)!, rows, tq, o.width);
      const tqNorm = o.qk_norm ? this.weights.get(`${p}temporal.q_norm`)! : undefined;
      for (let f = 0; f < frames; f++) {
        const angleOffset = f * a.temporal_head_dim;
        for (let k = 0; k < a.keys; k++) {
          const row = f * a.keys + k;
          for (let h = 0; h < a.temporal_heads; h++) {
            const off = (row * a.temporal_heads + h) * a.temporal_head_dim;
            if (tqNorm) rmsNormInplace(qArr, off, a.temporal_head_dim, a.rms_eps, tqNorm);
            rotateHalfSplit(qArr, off, a.temporal_head_dim, rotations, angleOffset);
          }
        }
      }
      const tAttn = this.attendTemporal(
        qArr, tapTemporalK[layer], tapTemporalV[layer], ring, layer, frames, a.keys,
        a.temporal_heads, a.temporal_kv_heads, a.temporal_head_dim, a.window, ringCap, layerKvStride, group, firstFrame,
      );
      const tOut = matmulT(tAttn, this.weights.get(`${p}temporal.output.weight`)!, rows, o.width, tq);
      for (let i = 0; i < x.length; i++) x[i] += tOut[i];

      rmsNormCopy(x, normBuf, rows, o.width, a.rms_eps);
      const sq = matmulT(normBuf, this.weights.get(`${p}spatial.query.weight`)!, rows, sd, o.width);
      if (o.qk_norm) {
        const sqNorm = this.weights.get(`${p}spatial.q_norm`)!;
        for (let row = 0; row < rows; row++) {
          for (let h = 0; h < a.spatial_heads; h++) {
            rmsNormInplace(sq, (row * a.spatial_heads + h) * a.spatial_head_dim, a.spatial_head_dim, a.rms_eps, sqNorm);
          }
        }
      }
      const sAttn = this.attendSpatial(sq, tapSpatialK[layer], tapSpatialV[layer], frames, a.keys, a.spatial_heads, a.spatial_head_dim);
      const sOut = matmulT(sAttn, this.weights.get(`${p}spatial.output.weight`)!, rows, o.width, sd);
      for (let i = 0; i < x.length; i++) x[i] += sOut[i];

      rmsNormCopy(x, normBuf, rows, o.width, a.rms_eps);
      let fOut: Float32Array;
      if (o.ffn_kind === "swiglu") {
        const gv = matmulT(
          normBuf,
          this.weights.get(`${p}ffn.gate_value.weight`)!,
          rows,
          2 * o.ffn_width,
          o.width,
          this.weights.get(`${p}ffn.gate_value.bias`),
        );
        const act = new Float32Array(rows * o.ffn_width);
        for (let r = 0; r < rows; r++) {
          for (let c = 0; c < o.ffn_width; c++) {
            const g = gv[r * 2 * o.ffn_width + c];
            const v = gv[r * 2 * o.ffn_width + o.ffn_width + c];
            act[r * o.ffn_width + c] = (g / (1 + Math.exp(-g))) * v;
          }
        }
        fOut = matmulT(
          act,
          this.weights.get(`${p}ffn.output.weight`)!,
          rows,
          o.width,
          o.ffn_width,
          this.weights.get(`${p}ffn.output.bias`),
        );
      } else {
        const up = matmulT(normBuf, this.weights.get(`${p}ffn.up.weight`)!, rows, o.ffn_width, o.width);
        for (let i = 0; i < up.length; i++) {
          const v = up[i] > 0 ? up[i] : 0;
          up[i] = v * v;
        }
        fOut = matmulT(up, this.weights.get(`${p}ffn.down.weight`)!, rows, o.width, o.ffn_width);
      }
      for (let i = 0; i < x.length; i++) x[i] += fOut[i];
    }

    rmsNormCopy(x, normBuf, rows, o.width, a.rms_eps, this.weights.get("outcome.output_norm")!);
    const tileRows = new Float32Array(frames * a.tile_keys * o.width);
    const regRows = new Float32Array(frames * o.width);
    for (let f = 0; f < frames; f++) {
      tileRows.set(normBuf.subarray(f * a.keys * o.width, (f * a.keys + a.tile_keys) * o.width), f * a.tile_keys * o.width);
      regRows.set(normBuf.subarray((f * a.keys + (a.keys - 1)) * o.width, (f * a.keys + a.keys) * o.width), f * o.width);
    }
    const ta = a.tile_keys * a.tile_families;
    const tAct = matmulT(
      tileRows,
      this.weights.get("outcome.readout.tile.weight")!,
      frames * a.tile_keys,
      a.tile_families * o.ending_classes,
      o.width,
      this.weights.get("outcome.readout.tile.bias")!,
    );
    const gAct = matmulT(
      regRows,
      this.weights.get("outcome.readout.global.weight")!,
      frames,
      a.global_actions * o.ending_classes,
      o.width,
      this.weights.get("outcome.readout.global.bias")!,
    );
    const actionProbs = new Float32Array(frames * a.actions * o.ending_classes);
    for (let f = 0; f < frames; f++) {
      actionProbs.set(tAct.subarray(f * ta * o.ending_classes, (f + 1) * ta * o.ending_classes), f * a.actions * o.ending_classes);
      actionProbs.set(
        gAct.subarray(f * a.global_actions * o.ending_classes, (f + 1) * a.global_actions * o.ending_classes),
        (f * a.actions + ta) * o.ending_classes,
      );
      for (let act = 0; act < a.actions; act++) {
        const off = (f * a.actions + act) * o.ending_classes;
        if (legalMasks[f * a.actions + act]) {
          softmaxInplace(actionProbs, off, o.ending_classes);
        } else {
          actionProbs.fill(0, off, off + o.ending_classes);
        }
      }
    }

    const ot = o.opponents * o.tile_danger_classes;
    const tdRaw = matmulT(
      tileRows,
      this.weights.get("outcome.tile_danger.weight")!,
      frames * a.tile_keys,
      2 * ot,
      o.width,
      this.weights.get("outcome.tile_danger.bias")!,
    );
    const phys = this.manifest.riichi.physical_tiles;
    const redRows = this.manifest.riichi.red_tile_rows;
    const tileDanger = new Float32Array(frames * phys * ot);
    for (let f = 0; f < frames; f++) {
      for (let p = 0; p < phys; p++) {
        const isRed = p >= a.tile_keys;
        const row = isRed ? redRows[p - a.tile_keys] : p;
        const slot = isRed ? 1 : 0;
        const src = (f * a.tile_keys + row) * 2 * ot + slot * ot;
        const dst = (f * phys + p) * ot;
        tileDanger.set(tdRaw.subarray(src, src + ot), dst);
        for (let opp = 0; opp < o.opponents; opp++) {
          softmaxInplace(tileDanger, dst + opp * o.tile_danger_classes, o.tile_danger_classes);
        }
      }
    }
    const valueProbs = matmulT(regRows, this.weights.get("outcome.value.weight")!,
      frames, o.value_bins, o.width, this.weights.get("outcome.value.bias")!);
    const temperature = matmulT(regRows, this.weights.get("outcome.temperature.weight")!,
      frames, 1, o.width, this.weights.get("outcome.temperature.bias")!);
    normalizeState(o, valueProbs, temperature);
    return { actionProbs, tileDanger, valueProbs, temperature };
  }

  public async advance(
    ring: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    selection: ForwardSelection = "all",
  ): Promise<ForwardOutput> {
    return this.run(ring as ReferenceRing, cells, legalMasks, frames, true, withOutcome, selection);
  }

  public async probe(
    parentRing: MikiriComputeRing,
    cells: Int16Array,
    legalMasks: Uint8Array,
    frames: number,
    withOutcome: boolean,
    selection: ForwardSelection = "all",
  ): Promise<ForwardOutput> {
    return this.run(parentRing as ReferenceRing, cells, legalMasks, frames, false, withOutcome, selection);
  }

  public destroy(): void {
    this.weights.clear();
  }
}
