// Mikiri v1 WebGPU Compute Shaders (mikiri_v1.wgsl)
//
// Supports four-player Riichi and three-player Sanma.
// Reads the exact same 64-byte-aligned BF16 (or FP32) Safetensors weights as C++17 & WASM:
//   - BF16 matrix weights are packed 2x uint16 per u32 and unpacked into FP32 registers via
//     `bitcast<f32>((word >> shift) << 16u)` with full FP32 accumulation.
//   - Embeddings, RMSNorms, RoPE, softmax, and ReLU^2 activation squares stay strictly in FP32
//     to guarantee zero FP16 overflow on squared activations.

override ATTN_KEYS: u32 = 0u;
override TEMPORAL_DIM: u32 = 0u;
override SPATIAL_DIM: u32 = 0u;

// 1. Field Embedding Sum + Key Bias + Norm-Preserving Alpha Rotation
// ---------------------------------------------------------------------------

struct MikiriEmbedParams {
    frames: u32,
    keys: u32,
    slots: u32,
    width: u32,
    cell_vocab: u32,
    log_alpha: f32,
    rope_base: f32,
    first_frame: u32,
};

@group(0) @binding(0) var<uniform> embed_params: MikiriEmbedParams;
// Cells packed as i32 [frames * keys * slots] (-1 = absent).
@group(0) @binding(1) var<storage, read> embed_cells: array<i32>;
@group(0) @binding(2) var<storage, read> embed_cell_table: array<f32>;  // [cell_vocab, width]
@group(0) @binding(3) var<storage, read> embed_key_table: array<f32>;   // [keys, width]
@group(0) @binding(4) var<storage, read_write> embed_out: array<f32>;   // [frames * keys, width]

@compute @workgroup_size(64, 1, 1)
fn embed_and_rotate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_d = embed_params.width / 2u;
    let total_rows = embed_params.frames * embed_params.keys;
    let row = gid.y;
    let j = gid.x;
    if (row >= total_rows || j >= half_d) {
        return;
    }
    let key_idx = row % embed_params.keys;
    let slot_base = (row + embed_params.first_frame * embed_params.keys) * embed_params.slots;

    var v0 = embed_key_table[key_idx * embed_params.width + j];
    var v1 = embed_key_table[key_idx * embed_params.width + (half_d + j)];

    for (var s: u32 = 0u; s < embed_params.slots; s = s + 1u) {
        let cid = embed_cells[slot_base + s];
        if (cid >= 0 && u32(cid) < embed_params.cell_vocab) {
            let base = u32(cid) * embed_params.width;
            v0 = v0 + embed_cell_table[base + j];
            v1 = v1 + embed_cell_table[base + (half_d + j)];
        }
    }

    let exponent = f32(j) / f32(half_d);
    let inv_freq = 1.0 / pow(embed_params.rope_base, exponent);
    let angle = embed_params.log_alpha * inv_freq;
    let c = cos(angle);
    let sn = sin(angle);

    let out_base = row * embed_params.width;
    embed_out[out_base + j] = v0 * c - v1 * sn;
    embed_out[out_base + (half_d + j)] = v1 * c + v0 * sn;
}

// 2. FP32 RMSNorm (weightless pre-folded or weighted output_norm)
// ---------------------------------------------------------------------------

struct MikiriRmsNormParams {
    rows: u32,
    dim: u32,
    use_weight: u32,
    eps: f32,
};

@group(0) @binding(0) var<uniform> rms_params: MikiriRmsNormParams;
@group(0) @binding(1) var<storage, read> rms_in: array<f32>;
@group(0) @binding(2) var<storage, read> rms_weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> rms_out: array<f32>;

var<workgroup> rms_partial: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn rmsnorm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= rms_params.rows) {
        return;
    }
    let tid = lid.x;
    let base = row * rms_params.dim;

    var sum_sq: f32 = 0.0;
    var i: u32 = tid;
    while (i < rms_params.dim) {
        let v = rms_in[base + i];
        sum_sq = sum_sq + v * v;
        i = i + 64u;
    }
    rms_partial[tid] = sum_sq;
    workgroupBarrier();

    var stride: u32 = 32u;
    while (stride > 0u) {
        if (tid < stride) {
            rms_partial[tid] = rms_partial[tid] + rms_partial[tid + stride];
        }
        workgroupBarrier();
        stride = stride / 2u;
    }

    let inv_rms = inverseSqrt(rms_partial[0] / f32(rms_params.dim) + rms_params.eps);
    i = tid;
    while (i < rms_params.dim) {
        var val = rms_in[base + i] * inv_rms;
        if (rms_params.use_weight != 0u) {
            val = val * rms_weight[i];
        }
        rms_out[base + i] = val;
        i = i + 64u;
    }
}

// 3. Tiled F32 x BF16 (and F32 x F32) Matrix Multiplication with FP32 Accum
// ---------------------------------------------------------------------------

struct MikiriGemmParams {
    m: u32,
    n: u32,
    k: u32,
    flags: u32,
};

@group(0) @binding(0) var<uniform> gemm_params: MikiriGemmParams;
@group(0) @binding(1) var<storage, read> gemm_a: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gemm_b_bf16: array<vec2<u32>>;
@group(0) @binding(3) var<storage, read> gemm_bias: array<f32>;     // [N]
@group(0) @binding(4) var<storage, read_write> gemm_c: array<f32>;  // [M, N]

const GEMM_RELU2: u32 = 2u;
const GEMM_RESIDUAL: u32 = 4u;

fn store_gemm(row: u32, col: u32, dot: f32) {
    if (row >= gemm_params.m || col >= gemm_params.n) {
        return;
    }
    let index = row * gemm_params.n + col;
    var x = dot;
    if ((gemm_params.flags & 1u) != 0u) {
        x += gemm_bias[col];
    }
    if ((gemm_params.flags & GEMM_RELU2) != 0u) {
        let v = max(x, 0.0);
        x = v * v;
    }
    if ((gemm_params.flags & GEMM_RESIDUAL) != 0u) {
        x = gemm_c[index] + x;
    }
    gemm_c[index] = x;
}

@group(0) @binding(5) var<storage, read> gemm_b_f32: array<vec4<f32>>;

override GEMM_ROWS: u32 = 16u;
override GEMM_ALIGNED: bool = false;
var<workgroup> tile_a: array<vec4<f32>, 16u * GEMM_ROWS>;
var<workgroup> tile_b: array<vec4<f32>, 272>;

fn load_gemm_a(row: u32, k: u32) -> vec4<f32> {
    if (row >= gemm_params.m || k >= gemm_params.k) {
        return vec4<f32>(0.0);
    }
    let start = row * gemm_params.k + k;
    if (GEMM_ALIGNED || (gemm_params.k & 3u) == 0u) {
        return gemm_a[start >> 2u];
    }
    var x = vec4<f32>(0.0);
    for (var lane = 0u; lane < min(4u, gemm_params.k - k); lane++) {
        let idx = start + lane;
        x[lane] = gemm_a[idx >> 2u][idx & 3u];
    }
    return x;
}

fn load_gemm_b_bf16(row: u32, k: u32) -> vec4<f32> {
    if (row >= gemm_params.n || k >= gemm_params.k) {
        return vec4<f32>(0.0);
    }
    let start = row * gemm_params.k + k;
    if (GEMM_ALIGNED || (gemm_params.k & 3u) == 0u) {
        let word = gemm_b_bf16[start >> 2u];
        return bitcast<vec4<f32>>(vec4<u32>(
            word.x << 16u, word.x & 0xffff0000u, word.y << 16u, word.y & 0xffff0000u));
    }
    var x = vec4<f32>(0.0);
    for (var lane = 0u; lane < min(4u, gemm_params.k - k); lane++) {
        let idx = start + lane;
        let word = gemm_b_bf16[idx >> 2u][(idx >> 1u) & 1u];
        x[lane] = bitcast<f32>(select(word << 16u, word & 0xffff0000u, (idx & 1u) != 0u));
    }
    return x;
}

fn load_gemm_b_f32(row: u32, k: u32) -> vec4<f32> {
    if (row >= gemm_params.n || k >= gemm_params.k) {
        return vec4<f32>(0.0);
    }
    let start = row * gemm_params.k + k;
    if (GEMM_ALIGNED || (gemm_params.k & 3u) == 0u) {
        return gemm_b_f32[start >> 2u];
    }
    var x = vec4<f32>(0.0);
    for (var lane = 0u; lane < min(4u, gemm_params.k - k); lane++) {
        let idx = start + lane;
        x[lane] = gemm_b_f32[idx >> 2u][idx & 3u];
    }
    return x;
}

fn stage_gemm_a(row: u32, slot: u32, k: u32) {
    tile_a[slot] = load_gemm_a(row, k);
    tile_a[slot + 128u] = load_gemm_a(row + 8u, k);
    if (GEMM_ROWS == 32u) {
        tile_a[slot + 256u] = load_gemm_a(row + 16u, k);
        tile_a[slot + 384u] = load_gemm_a(row + 24u, k);
    }
}

fn accumulate_four(sum: f32, x: vec4<f32>, w: vec4<f32>) -> f32 {
    var acc = sum;
    acc += x.x * w.x;
    acc += x.y * w.y;
    acc += x.z * w.z;
    acc += x.w * w.w;
    return acc;
}

@compute @workgroup_size(16, 8, 1)
fn gemm_bf16(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * GEMM_ROWS + lid.y;
    let col = wg.x * 16u + lid.y;
    let slot = lid.y * 16u + lid.x;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var base = 0u; base < gemm_params.k; base += 64u) {
        let k = base + 4u * lid.x;
        stage_gemm_a(row, slot, k);
        tile_b[lid.y * 17u + lid.x] = load_gemm_b_bf16(col, k);
        tile_b[(lid.y + 8u) * 17u + lid.x] = load_gemm_b_bf16(col + 8u, k);
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            let w = tile_b[lid.x * 17u + j];
            let x0 = tile_a[lid.y * 16u + j];
            acc0 = accumulate_four(acc0, x0, w);
            let x1 = tile_a[lid.y * 16u + j + 128u];
            acc1 = accumulate_four(acc1, x1, w);
            if (GEMM_ROWS == 32u) {
                let x2 = tile_a[lid.y * 16u + j + 256u];
                acc2 = accumulate_four(acc2, x2, w);
                let x3 = tile_a[lid.y * 16u + j + 384u];
                acc3 = accumulate_four(acc3, x3, w);
            }
        }
        workgroupBarrier();
    }
    store_gemm(row, wg.x * 16u + lid.x, acc0);
    store_gemm(row + 8u, wg.x * 16u + lid.x, acc1);
    if (GEMM_ROWS == 32u) {
        store_gemm(row + 16u, wg.x * 16u + lid.x, acc2);
        store_gemm(row + 24u, wg.x * 16u + lid.x, acc3);
    }
}

@compute @workgroup_size(16, 8, 1)
fn gemm_f32(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.y * GEMM_ROWS + lid.y;
    let col = wg.x * 16u + lid.y;
    let slot = lid.y * 16u + lid.x;
    var acc0 = 0.0;
    var acc1 = 0.0;
    var acc2 = 0.0;
    var acc3 = 0.0;
    for (var base = 0u; base < gemm_params.k; base += 64u) {
        let k = base + 4u * lid.x;
        stage_gemm_a(row, slot, k);
        tile_b[lid.y * 17u + lid.x] = load_gemm_b_f32(col, k);
        tile_b[(lid.y + 8u) * 17u + lid.x] = load_gemm_b_f32(col + 8u, k);
        workgroupBarrier();
        for (var j = 0u; j < 16u; j++) {
            let w = tile_b[lid.x * 17u + j];
            let x0 = tile_a[lid.y * 16u + j];
            acc0 = accumulate_four(acc0, x0, w);
            let x1 = tile_a[lid.y * 16u + j + 128u];
            acc1 = accumulate_four(acc1, x1, w);
            if (GEMM_ROWS == 32u) {
                let x2 = tile_a[lid.y * 16u + j + 256u];
                acc2 = accumulate_four(acc2, x2, w);
                let x3 = tile_a[lid.y * 16u + j + 384u];
                acc3 = accumulate_four(acc3, x3, w);
            }
        }
        workgroupBarrier();
    }
    store_gemm(row, wg.x * 16u + lid.x, acc0);
    store_gemm(row + 8u, wg.x * 16u + lid.x, acc1);
    if (GEMM_ROWS == 32u) {
        store_gemm(row + 16u, wg.x * 16u + lid.x, acc2);
        store_gemm(row + 24u, wg.x * 16u + lid.x, acc3);
    }
}

// 4. Temporal QK-Norm + RoPE + Ring KV Write (or Read-Only Probe Overlay)
// ---------------------------------------------------------------------------

struct MikiriTemporalPrepParams {
    frames: u32,
    keys: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    ring_cap: u32,      // window - 1
    base_pos: u32,      // starting logical frame position
    layer_idx: u32,
    write_ring: u32,    // 1 = commit directly into ring_kv; 0 = probe mode (write only to new_kv)
    rms_eps: f32,
    rope_base: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> tprep: MikiriTemporalPrepParams;
@group(0) @binding(1) var<storage, read> tprep_qkv: array<f32>;         // [frames * keys, (h_q + 2*h_kv)*d]
@group(0) @binding(2) var<storage, read> tprep_q_norm: array<f32>;      // [d]
@group(0) @binding(3) var<storage, read> tprep_k_norm: array<f32>;      // [d]
@group(0) @binding(4) var<storage, read_write> tprep_q_out: array<f32>; // [frames * keys * h_q, d]
@group(0) @binding(5) var<storage, read_write> tprep_k_new: array<f32>; // [frames * keys * h_kv, d]
@group(0) @binding(6) var<storage, read_write> tprep_v_new: array<f32>; // [frames * keys * h_kv, d]
// Resident GPU RingHistory: [layers, 2 (K/V), keys * h_kv, ring_cap, d] in FP32.
@group(0) @binding(7) var<storage, read_write> tprep_ring_kv: array<f32>;

@compute @workgroup_size(32, 1, 1)
fn temporal_qk_norm_rope_write(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let keys = select(tprep.keys, ATTN_KEYS, ATTN_KEYS != 0u);
    let d = select(tprep.head_dim, TEMPORAL_DIM, TEMPORAL_DIM != 0u);
    let half_d = d / 2u;
    let heads = tprep.h_q + tprep.h_kv;
    let kv_slots = keys * tprep.h_kv;
    for (var idx = wg.x; idx < tprep.frames * keys * heads; idx += grid.x) {
        let row = idx / heads;
        let h = idx % heads;
        let pos = tprep.base_pos + row / keys;
        let src = (row * (heads + tprep.h_kv) + h) * d;
        var sq = 0.0;
        for (var i = 0u; i < d; i++) {
            let v = tprep_qkv[src + i];
            sq += v * v;
        }
        let inv_rms = inverseSqrt(sq / f32(tprep.head_dim) + tprep.rms_eps);
        for (var j = lane; j < half_d; j += 32u) {
            let angle = f32(pos) / pow(tprep.rope_base, f32(j) / f32(tprep.head_dim / 2u));
            let c = cos(angle);
            let sn = sin(angle);
            let x0 = tprep_qkv[src + j] * inv_rms;
            let x1 = tprep_qkv[src + half_d + j] * inv_rms;
            if (h < tprep.h_q) {
                let dst = (row * tprep.h_q + h) * d + j;
                let q0 = x0 * tprep_q_norm[j];
                let q1 = x1 * tprep_q_norm[half_d + j];
                tprep_q_out[dst] = q0 * c - q1 * sn;
                tprep_q_out[dst + half_d] = q1 * c + q0 * sn;
            } else {
                let kv_h = h - tprep.h_q;
                let dst = (row * tprep.h_kv + kv_h) * d + j;
                let k0 = x0 * tprep_k_norm[j];
                let k1 = x1 * tprep_k_norm[half_d + j];
                let rk0 = k0 * c - k1 * sn;
                let rk1 = k1 * c + k0 * sn;
                let v_src = src + tprep.h_kv * d + j;
                let v0 = tprep_qkv[v_src];
                let v1 = tprep_qkv[v_src + half_d];
                tprep_k_new[dst] = rk0;
                tprep_k_new[dst + half_d] = rk1;
                tprep_v_new[dst] = v0;
                tprep_v_new[dst + half_d] = v1;
                if (tprep.write_ring != 0u) {
                    let line = 2u * tprep.layer_idx * kv_slots + (row % keys) * tprep.h_kv + kv_h;
                    let key = (line * tprep.ring_cap + pos % tprep.ring_cap) * d + j;
                    let value = key + kv_slots * tprep.ring_cap * d;
                    tprep_ring_kv[key] = rk0;
                    tprep_ring_kv[key + half_d] = rk1;
                    tprep_ring_kv[value] = v0;
                    tprep_ring_kv[value + half_d] = v1;
                }
            }
        }
    }
}

// 5. Causal Sliding-Window Temporal GQA over RingHistory + Current Chunk
// ---------------------------------------------------------------------------

struct MikiriTemporalAttnParams {
    frames: u32,
    keys: u32,
    h_q: u32,
    h_kv: u32,
    head_dim: u32,
    window: u32,
    ring_cap: u32,
    base_pos: u32,
    valid_hist: u32,    // min(base_pos, ring_cap)
    layer_idx: u32,
    first_frame: u32,
    first_query: u32,
};

@group(0) @binding(0) var<uniform> tattn: MikiriTemporalAttnParams;
@group(0) @binding(1) var<storage, read> tattn_q: array<f32>;       // [frames * keys * h_q, d]
@group(0) @binding(2) var<storage, read> tattn_k_new: array<f32>;   // [frames * keys * h_kv, d]
@group(0) @binding(3) var<storage, read> tattn_v_new: array<f32>;   // [frames * keys * h_kv, d]
@group(0) @binding(4) var<storage, read> tattn_ring_kv: array<f32>; // [layers, 2, keys*h_kv, ring_cap, d]
@group(0) @binding(5) var<storage, read_write> tattn_out: array<f32>; // [frames * keys, h_q * d]

const ATTENTION_TILE: u32 = 256u;
var<workgroup> temporal_scores: array<vec2<f32>, ATTENTION_TILE>;
var<workgroup> value_offsets: array<u32, ATTENTION_TILE>;

fn temporal_dim() -> u32 {
    return select(tattn.head_dim, TEMPORAL_DIM, TEMPORAL_DIM != 0u);
}

fn temporal_offset(pos: u32, stream: u32) -> u32 {
    let keys = select(tattn.keys, ATTN_KEYS, ATTN_KEYS != 0u);
    let streams = keys * tattn.h_kv;
    if (pos >= tattn.base_pos) {
        return ((pos - tattn.base_pos) * streams + stream) * temporal_dim();
    }
    let line = 2u * tattn.layer_idx * streams + stream;
    return (line * tattn.ring_cap + pos % tattn.ring_cap) * temporal_dim();
}

fn temporal_dot(pos: u32, stream: u32, q: vec2<u32>) -> vec2<f32> {
    let d = temporal_dim();
    let key = temporal_offset(pos, stream);
    var dot = vec2<f32>(0.0);
    if (pos >= tattn.base_pos) {
        for (var i = 0u; i < d; i++) {
            dot += vec2<f32>(tattn_q[q.x + i], tattn_q[q.y + i]) * tattn_k_new[key + i];
        }
    } else {
        for (var i = 0u; i < d; i++) {
            dot += vec2<f32>(tattn_q[q.x + i], tattn_q[q.y + i]) * tattn_ring_kv[key + i];
        }
    }
    return dot * inverseSqrt(f32(tattn.head_dim));
}

@compute @workgroup_size(64, 1, 1)
fn temporal_gqa_attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let keys = select(tattn.keys, ATTN_KEYS, ATTN_KEYS != 0u);
    let repeats = tattn.h_q / tattn.h_kv;
    let tiles = (repeats + 1u) / 2u;
    let total = tattn.frames * keys * tattn.h_kv * tiles;
    let d = temporal_dim();
    let v_offset = keys * tattn.h_kv * tattn.ring_cap * d;
    for (var idx = wg.x; idx < total; idx += grid.x) {
        let row = idx / (tiles * tattn.h_kv);
        let frame = tattn.first_frame + row / keys;
        let kv_head = (idx / tiles) % tattn.h_kv;
        let stream = (row % keys) * tattn.h_kv + kv_head;
        let len = min(tattn.valid_hist + frame + 1u, tattn.window);
        let start = tattn.base_pos + frame + 1u - len;
        let head = idx % tiles * 2u;
        let count = min(2u, repeats - head);
        let first = (row * tattn.h_q + kv_head * repeats + head) * d;
        let q0 = first + tattn.first_query * keys * tattn.h_q * d;
        let q = vec2<u32>(q0, q0 + (count - 1u) * d);
        var max_score = vec2<f32>(-1.0e30);
        for (var base = 0u; base < len; base += ATTENTION_TILE) {
            let n = min(ATTENTION_TILE, len - base);
            for (var j = lane; j < n; j += 64u) {
                temporal_scores[j] = temporal_dot(start + base + j, stream, q);
                value_offsets[j] = temporal_offset(start + base + j, stream);
            }
            workgroupBarrier();
            for (var j = 0u; j < n; j++) {
                max_score = max(max_score, temporal_scores[j]);
            }
            workgroupBarrier();
        }

        for (var col = 0u; col < d; col += 64u) {
            let i = col + lane;
            var sum_exp = vec2<f32>(0.0);
            var value = vec2<f32>(0.0);
            for (var base = 0u; base < len; base += ATTENTION_TILE) {
                let n = min(ATTENTION_TILE, len - base);
                if (len > ATTENTION_TILE) {
                    for (var j = lane; j < n; j += 64u) {
                        temporal_scores[j] = temporal_dot(start + base + j, stream, q);
                        value_offsets[j] = temporal_offset(start + base + j, stream);
                    }
                    workgroupBarrier();
                }
                if (i < d) {
                    for (var j = 0u; j < n; j++) {
                        let pos = start + base + j;
                        let addr = value_offsets[j] + i;
                        let w = exp(temporal_scores[j] - max_score);
                        sum_exp += w;
                        if (pos >= tattn.base_pos) {
                            value += w * tattn_v_new[addr];
                        } else {
                            value += w * tattn_ring_kv[addr + v_offset];
                        }
                    }
                }
                workgroupBarrier();
            }
            if (i < d) {
                let result = value * (vec2<f32>(1.0) / sum_exp);
                for (var h = 0u; h < count; h++) {
                    tattn_out[first + h * d + i] = result[h];
                }
            }
        }
    }
}

// 6. Spatial QK-Norm + Full K x K Multi-Head Attention
// ---------------------------------------------------------------------------

struct MikiriSpatialParams {
    frames: u32,
    keys: u32,
    heads: u32,
    head_dim: u32,
    rms_eps: f32,
    first_kv: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> sp: MikiriSpatialParams;
@group(0) @binding(1) var<storage, read> sp_qkv: array<f32>;         // [frames * keys, 3 * heads * d]
@group(0) @binding(2) var<storage, read> sp_q_norm: array<f32>;      // [d]
@group(0) @binding(3) var<storage, read> sp_k_norm: array<f32>;      // [d]
@group(0) @binding(4) var<storage, read_write> sp_q_buf: array<f32>; // [frames * keys * heads, d]
@group(0) @binding(5) var<storage, read_write> sp_k_buf: array<f32>; // [frames * keys * heads, d]
@group(0) @binding(6) var<storage, read_write> sp_out: array<f32>;   // [frames * keys, heads * d]

@compute @workgroup_size(32, 1, 1)
fn spatial_qk_norm(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let total = sp.frames * select(sp.keys, ATTN_KEYS, ATTN_KEYS != 0u) * sp.heads;
    let d = select(sp.head_dim, SPATIAL_DIM, SPATIAL_DIM != 0u);
    let sd = sp.heads * d;
    for (var idx = wg.x; idx < total; idx += grid.x) {
        let h = idx % sp.heads;
        let row = idx / sp.heads;
        let q_src = row * 3u * sd + h * d;
        let k_src = row * 3u * sd + sd + h * d;

        var sq_q = 0.0;
        var sq_k = 0.0;
        for (var i = 0u; i < d; i++) {
            let qv = sp_qkv[q_src + i];
            let kv = sp_qkv[k_src + i];
            sq_q += qv * qv;
            sq_k += kv * kv;
        }
        let inv_q = inverseSqrt(sq_q / f32(sp.head_dim) + sp.rms_eps);
        let inv_k = inverseSqrt(sq_k / f32(sp.head_dim) + sp.rms_eps);
        let dst = idx * d;
        for (var i = lane; i < d; i += 32u) {
            sp_q_buf[dst + i] = sp_qkv[q_src + i] * inv_q * sp_q_norm[i];
            sp_k_buf[dst + i] = sp_qkv[k_src + i] * inv_k * sp_k_norm[i];
        }
    }
}

var<workgroup> spatial_scores: array<vec4<f32>, 64>;

@compute @workgroup_size(64, 1, 1)
fn spatial_mha_attend(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let keys = select(sp.keys, ATTN_KEYS, ATTN_KEYS != 0u);
    let tiles = (keys + 3u) / 4u;
    let total = sp.frames * tiles * sp.heads;
    let d = select(sp.head_dim, SPATIAL_DIM, SPATIAL_DIM != 0u);
    let sd = sp.heads * d;
    let scale = inverseSqrt(f32(sp.head_dim));
    for (var idx = wg.x; idx < total; idx += grid.x) {
        let frame = idx / (sp.heads * tiles);
        let source_frame = frame + sp.first_kv;
        let h = idx % sp.heads;
        let offset = idx / sp.heads % tiles * 4u;
        let count = min(4u, keys - offset);
        let q = ((frame * keys + offset) * sp.heads + h) * d;
        let qs = vec4<u32>(q) + min(vec4<u32>(0u, 1u, 2u, 3u), vec4<u32>(count - 1u)) * sd;
        if (lane < keys) {
            let k = (source_frame * keys + lane) * sd + h * d;
            var dot = vec4<f32>(0.0);
            for (var i = 0u; i < d; i++) {
                let queries = vec4<f32>(sp_q_buf[qs.x + i], sp_q_buf[qs.y + i],
                                         sp_q_buf[qs.z + i], sp_q_buf[qs.w + i]);
                dot += queries * sp_k_buf[k + i];
            }
            spatial_scores[lane] = dot * scale;
        }
        workgroupBarrier();
        var max_score = vec4<f32>(-1.0e30);
        for (var j = 0u; j < keys; j++) {
            max_score = max(max_score, spatial_scores[j]);
        }
        for (var i = lane; i < d; i += 64u) {
            var sum_exp = vec4<f32>(0.0);
            var value = vec4<f32>(0.0);
            for (var j = 0u; j < keys; j++) {
                let v = ((source_frame * keys + j) * 3u + 2u) * sd + h * d;
                let w = exp(spatial_scores[j] - max_score);
                sum_exp += w;
                value += w * sp_qkv[v + i];
            }
            let v = value * (vec4<f32>(1.0) / sum_exp);
            for (var j = 0u; j < count; j++) {
                sp_out[q + j * sd + i] = v[j];
            }
        }
        workgroupBarrier();
    }
}

// 7. Elementwise Activations & Residual Add (Strictly FP32)
// ---------------------------------------------------------------------------

struct MikiriElemParams {
    count: u32,
    inner_width: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> elem_params: MikiriElemParams;
@group(0) @binding(1) var<storage, read_write> elem_x: array<f32>;
@group(0) @binding(2) var<storage, read> elem_y: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn relu2_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    let v = max(elem_x[i], 0.0);
    elem_x[i] = v * v;
}

@compute @workgroup_size(64, 1, 1)
fn swiglu_act(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    let w = elem_params.inner_width;
    let row = i / w;
    let col = i % w;
    let g = elem_y[row * 2u * w + col];
    let v = elem_y[row * 2u * w + w + col];
    let silu = g / (1.0 + exp(-g));
    elem_x[i] = silu * v;
}

@compute @workgroup_size(64, 1, 1)
fn residual_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= elem_params.count) {
        return;
    }
    elem_x[i] = elem_x[i] + elem_y[i];
}

// 8. Policy Readout Masking & FP32 Softmax
// ---------------------------------------------------------------------------

struct MikiriSoftmaxParams {
    frames: u32,
    actions: u32,
    tile_actions: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> sm_params: MikiriSoftmaxParams;
@group(0) @binding(1) var<storage, read> sm_tile_logits: array<f32>;    // [frames, tile_actions]
@group(0) @binding(2) var<storage, read> sm_global_logits: array<f32>;  // [frames, global_actions]
@group(0) @binding(3) var<storage, read> sm_legal_mask: array<u32>;     // [frames * actions] (0/1)
@group(0) @binding(4) var<storage, read_write> sm_logits: array<f32>;   // [frames, actions]
@group(0) @binding(5) var<storage, read_write> sm_probs: array<f32>;    // [frames, actions]

var<workgroup> policy_values: array<f32, 684>;
var<workgroup> policy_max: array<f32, 64>;

@compute @workgroup_size(64, 1, 1)
fn readout_mask_softmax(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let f = wg.x;
    let count = sm_params.actions;
    let ta = sm_params.tile_actions;
    let base = f * count;
    var mx = -1.0e30;
    for (var a = lane; a < count; a += 64u) {
        var x = -1.0e30;
        if (sm_legal_mask[base + a] != 0u) {
            if (a < ta) {
                x = sm_tile_logits[f * ta + a];
            } else {
                x = sm_global_logits[f * (count - ta) + a - ta];
            }
        }
        sm_logits[base + a] = x;
        policy_values[a] = x;
        mx = max(mx, x);
    }
    policy_max[lane] = mx;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if (lane < stride) {
            policy_max[lane] = max(policy_max[lane], policy_max[lane + stride]);
        }
        workgroupBarrier();
    }
    for (var a = lane; a < count; a += 64u) {
        let w = exp(policy_values[a] - policy_max[0]);
        policy_values[a] = select(0.0, w, sm_legal_mask[base + a] != 0u);
    }
    workgroupBarrier();
    var sum = 0.0;
    for (var a = 0u; a < count; a++) {
        sum += policy_values[a];
    }
    let inv = select(0.0, 1.0 / sum, sum > 0.0);
    for (var a = lane; a < count; a += 64u) {
        sm_probs[base + a] = policy_values[a] * inv;
    }
}

// 9. Outcome Decoder Tile Danger Gather & Softmax
// ---------------------------------------------------------------------------

struct MikiriTileDangerParams {
    frames: u32,
    tile_keys: u32,
    red_count: u32,
    opponents: u32,
    danger_classes: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> td_params: MikiriTileDangerParams;
// Raw tile danger head logits: [frames * tile_keys, 2 * opponents * danger_classes]
@group(0) @binding(1) var<storage, read> td_raw: array<f32>;
@group(0) @binding(2) var<storage, read> td_red_rows: array<u32>;
// Output probabilities: [frames, tile_keys + red_count, opponents, danger_classes]
@group(0) @binding(3) var<storage, read_write> td_probs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn outcome_tile_danger_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let phys = td_params.tile_keys + td_params.red_count;
    let total = td_params.frames * phys * td_params.opponents;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }
    let opp = idx % td_params.opponents;
    let pt_idx = (idx / td_params.opponents) % phys;
    let f = idx / (phys * td_params.opponents);
    let c = td_params.danger_classes;
    let ot = td_params.opponents * c;

    let is_red = pt_idx >= td_params.tile_keys;
    var row: u32 = pt_idx;
    if (is_red) {
        row = td_red_rows[pt_idx - td_params.tile_keys];
    }
    let slot = select(0u, 1u, is_red);
    let src_base = (f * td_params.tile_keys + row) * (2u * ot) + slot * ot + opp * c;
    let dst_base = idx * c;

    var max_v: f32 = -1.0e30;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        max_v = max(max_v, td_raw[src_base + k]);
    }
    var sum_e: f32 = 0.0;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        let e = exp(td_raw[src_base + k] - max_v);
        td_probs[dst_base + k] = e;
        sum_e = sum_e + e;
    }
    let inv_s = 1.0 / sum_e;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        td_probs[dst_base + k] = td_probs[dst_base + k] * inv_s;
    }
}

// 10. Key-Row Slice Extraction (Tile Rows [0..tile_keys) or Register [keys-1])
// ---------------------------------------------------------------------------

struct MikiriSliceParams {
    frames: u32,
    src_keys: u32,
    start_key: u32,
    out_keys: u32,
    width: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> slice_params: MikiriSliceParams;
@group(0) @binding(1) var<storage, read> slice_in: array<f32>;
@group(0) @binding(2) var<storage, read_write> slice_out: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn extract_key_rows(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = slice_params.frames * slice_params.out_keys * slice_params.width;
    if (idx >= total) {
        return;
    }
    let col = idx % slice_params.width;
    let out_row = idx / slice_params.width;
    let f = out_row / slice_params.out_keys;
    let k = out_row % slice_params.out_keys;
    let src_row = f * slice_params.src_keys + (slice_params.start_key + k);
    slice_out[idx] = slice_in[src_row * slice_params.width + col];
}

// 11. Outcome Action-Ending Softmax ([frames, actions, ending_classes])
// ---------------------------------------------------------------------------

struct MikiriOutcomeActionParams {
    frames: u32,
    actions: u32,
    tile_actions: u32,
    ending_classes: u32,
};

@group(0) @binding(0) var<uniform> oa_params: MikiriOutcomeActionParams;
@group(0) @binding(1) var<storage, read> oa_tile_logits: array<f32>;
@group(0) @binding(2) var<storage, read> oa_global_logits: array<f32>;
@group(0) @binding(3) var<storage, read> oa_legal_mask: array<u32>;
@group(0) @binding(4) var<storage, read_write> oa_probs: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn outcome_action_softmax(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = oa_params.frames * oa_params.actions;
    if (idx >= total) {
        return;
    }
    let a = idx % oa_params.actions;
    let f = idx / oa_params.actions;
    let c = oa_params.ending_classes;
    let dst_base = idx * c;
    if (oa_legal_mask[idx] == 0u) {
        for (var k: u32 = 0u; k < c; k = k + 1u) {
            oa_probs[dst_base + k] = 0.0;
        }
        return;
    }
    let ta = oa_params.tile_actions;
    let ga = oa_params.actions - ta;
    let is_tile = a < ta;
    var src_base: u32 = 0u;
    if (is_tile) {
        src_base = (f * ta + a) * c;
    } else {
        src_base = (f * ga + (a - ta)) * c;
    }

    var max_v: f32 = -1.0e30;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        var v: f32 = 0.0;
        if (is_tile) {
            v = oa_tile_logits[src_base + k];
        } else {
            v = oa_global_logits[src_base + k];
        }
        max_v = max(max_v, v);
    }
    var sum_e: f32 = 0.0;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        var v: f32 = 0.0;
        if (is_tile) {
            v = oa_tile_logits[src_base + k];
        } else {
            v = oa_global_logits[src_base + k];
        }
        let e = exp(v - max_v);
        oa_probs[dst_base + k] = e;
        sum_e = sum_e + e;
    }
    let inv_s = 1.0 / sum_e;
    for (var k: u32 = 0u; k < c; k = k + 1u) {
        oa_probs[dst_base + k] = oa_probs[dst_base + k] * inv_s;
    }
}

// 12. Atomic Post-Attention Ring KV Commit (prevents wraparound clobber)
// ---------------------------------------------------------------------------

struct MikiriRingCommitParams {
    frames: u32,
    keys: u32,
    h_kv: u32,
    head_dim: u32,
    ring_cap: u32,
    base_pos: u32,
    layer_idx: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> rc_params: MikiriRingCommitParams;
@group(0) @binding(1) var<storage, read> rc_k_new: array<f32>;
@group(0) @binding(2) var<storage, read> rc_v_new: array<f32>;
@group(0) @binding(3) var<storage, read_write> rc_ring_kv: array<f32>;

@compute @workgroup_size(64, 1, 1)
fn temporal_ring_commit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let keep = min(rc_params.frames, rc_params.ring_cap);
    let start_f = rc_params.frames - keep;
    let total = keep * rc_params.keys * rc_params.h_kv * rc_params.head_dim;
    if (idx >= total) {
        return;
    }
    let d = rc_params.head_dim;
    let i = idx % d;
    let kv_row = idx / d;
    let h = kv_row % rc_params.h_kv;
    let row = kv_row / rc_params.h_kv;
    let f = start_f + (row / rc_params.keys);
    let k_idx = row % rc_params.keys;
    let slot = (rc_params.base_pos + f) % rc_params.ring_cap;

    let src_idx = ((f * rc_params.keys + k_idx) * rc_params.h_kv + h) * d + i;
    let kv_slots = rc_params.keys * rc_params.h_kv;
    let layer_stride = 2u * kv_slots * rc_params.ring_cap * d;
    let kv_line = k_idx * rc_params.h_kv + h;
    let k_dst = rc_params.layer_idx * layer_stride + (kv_line * rc_params.ring_cap + slot) * d + i;
    let v_dst = k_dst + kv_slots * rc_params.ring_cap * d;
    rc_ring_kv[k_dst] = rc_k_new[src_idx];
    rc_ring_kv[v_dst] = rc_v_new[src_idx];
}

// 13. Outcome Decoder Query Prep (Optional Q-Norm + Temporal RoPE)
// ---------------------------------------------------------------------------

struct MikiriOutcomeQPrepParams {
    frames: u32,
    keys: u32,
    heads: u32,
    head_dim: u32,
    base_pos: u32,
    use_q_norm: u32,
    use_rope: u32,
    rms_eps: f32,
    rope_base: f32,
    first_frame: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> oqp: MikiriOutcomeQPrepParams;
@group(0) @binding(1) var<storage, read_write> oqp_q: array<f32>;
@group(0) @binding(2) var<storage, read> oqp_q_norm: array<f32>;

@compute @workgroup_size(32, 1, 1)
fn outcome_q_prep(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let total = oqp.frames * oqp.keys * oqp.heads;
    let d = oqp.head_dim;
    let half_d = d / 2u;
    for (var idx = wg.x; idx < total; idx += grid.x) {
        let base = idx * d;
        var inv = 1.0;
        if (oqp.use_q_norm != 0u) {
            var sq = 0.0;
            for (var i = 0u; i < d; i++) {
                let v = oqp_q[base + i];
                sq += v * v;
            }
            inv = inverseSqrt(sq / f32(d) + oqp.rms_eps);
            storageBarrier();
        }
        if (oqp.use_rope != 0u) {
            let pos = oqp.base_pos + oqp.first_frame + idx / (oqp.heads * oqp.keys);
            for (var j = lane; j < half_d; j += 32u) {
                var x0 = oqp_q[base + j];
                var x1 = oqp_q[base + half_d + j];
                if (oqp.use_q_norm != 0u) {
                    x0 = x0 * inv * oqp_q_norm[j];
                    x1 = x1 * inv * oqp_q_norm[half_d + j];
                }
                let angle = f32(pos) / pow(oqp.rope_base, f32(j) / f32(half_d));
                let c = cos(angle);
                let sn = sin(angle);
                oqp_q[base + j] = x0 * c - x1 * sn;
                oqp_q[base + half_d + j] = x1 * c + x0 * sn;
            }
        } else if (oqp.use_q_norm != 0u) {
            for (var i = lane; i < d; i += 32u) {
                oqp_q[base + i] = oqp_q[base + i] * inv * oqp_q_norm[i];
            }
        }
    }
}
