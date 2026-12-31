#include "mikiri/core/runtime.hpp"
#include "mikiri/core/gemm.hpp"
#include "mikiri/core/softmax.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#if !defined(__EMSCRIPTEN__) && !defined(_M_ARM64EC) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || defined(_M_X64))
#define MIKIRI_AVX_ATTENTION
#include "mikiri/core/x86.hpp"
#endif
#if defined(__SSE__) || defined(_M_X64) || defined(MIKIRI_AVX_ATTENTION)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#include "mikiri/core/compact_arm.hpp"
#elif defined(__wasm_simd128__)
#include <wasm_simd128.h>
#endif

namespace mikiri {
namespace {

constexpr size_t scratch_alignment = 64;
constexpr size_t scratch_padding = scratch_alignment / sizeof(float) - 1;

inline float* aligned_data(std::vector<float>& storage) {
    const size_t bytes = -reinterpret_cast<uintptr_t>(storage.data()) & (scratch_alignment - 1);
    return storage.data() + bytes / sizeof(float);
}

inline void relu_squared(float* values, size_t count) {
    size_t i = 0;
#if defined(__AVX512F__)
    const __m512 zero = _mm512_setzero_ps();
    for (; i + 16 <= count; i += 16) {
        const __m512 x = _mm512_loadu_ps(values + i);
        const __m512 v = _mm512_maskz_mov_ps(_mm512_cmp_ps_mask(x, zero, _CMP_GT_OQ), x);
        _mm512_storeu_ps(values + i, _mm512_mul_ps(v, v));
    }
#elif defined(__SSE__) || defined(_M_X64)
    for (; i + 4 <= count; i += 4) {
        const __m128 v = _mm_max_ps(_mm_loadu_ps(values + i), _mm_setzero_ps());
        _mm_storeu_ps(values + i, _mm_mul_ps(v, v));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4 <= count; i += 4) {
        const auto x = vld1q_f32(values + i);
        const auto v = vbslq_f32(vcgtzq_f32(x), x, vdupq_n_f32(0.0f));
        vst1q_f32(values + i, vmulq_f32(v, v));
    }
#elif defined(__wasm_simd128__)
    for (; i + 4 <= count; i += 4) {
        const auto x = wasm_v128_load(values + i);
        const auto v = wasm_v128_and(x, wasm_f32x4_gt(x, wasm_f32x4_splat(0.0f)));
        wasm_v128_store(values + i, wasm_f32x4_mul(v, v));
    }
#endif
    for (; i < count; ++i) {
        const float v = values[i] > 0.0f ? values[i] : 0.0f;
        values[i] = v * v;
    }
}

#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
void round_bf16_avx(float* x, int count, uint8_t* packed) {
    const auto sign = _mm256_set1_epi32(0x7fffffff);
    const auto inf = _mm256_set1_epi32(0x7f800000);
    const auto quiet = _mm256_set1_epi32(0x40);
    const auto tie = _mm256_set1_epi32(1);
    const auto base = _mm256_set1_epi32(0x7fff);
    for (int i = 0; i < count; i += 16) {
        __m256i v[2];
        for (int t = 0; t < 2; ++t) {
            const auto u = _mm256_castps_si256(_mm256_loadu_ps(x + i + t*8));
            const auto nan = _mm256_cmpgt_epi32(_mm256_and_si256(u, sign), inf);
            const auto high = _mm256_srli_epi32(u, 16);
            const auto add = _mm256_add_epi32(base, _mm256_and_si256(high, tie));
            const auto bits = _mm256_srli_epi32(_mm256_add_epi32(u, add), 16);
            v[t] = _mm256_blendv_epi8(bits, _mm256_or_si256(high, quiet), nan);
            _mm256_storeu_ps(x + i + t*8, _mm256_castsi256_ps(_mm256_slli_epi32(v[t], 16)));
        }
        if (packed) {
            const auto p = _mm256_permute4x64_epi64(_mm256_packus_epi32(v[0], v[1]), 0xd8);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(packed + 2*i), p);
        }
    }
}
#endif

inline void round_bf16(float* x, int count, uint8_t* packed = nullptr) {
#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
    if (count % 16 == 0 && detail::x86_level() != detail::X86Level::baseline) {
        return round_bf16_avx(x, count, packed);
    }
#endif
    for (int i = 0; i < count; ++i) {
        const uint16_t bits = f32_to_bf16_rne(x[i]);
        x[i] = bf16_to_f32(bits);
        if (packed) std::memcpy(packed + i * sizeof(bits), &bits, sizeof(bits));
    }
}

inline void temporal_scores(const float* query, const float* keys, int count, int dim, float scale, float* scores) {
    int j = 0;
    // Independent keys share each query load. Each dot still sums in dimension order.
    constexpr int block = 4;
    for (; j + block <= count; j += block) {
        float dots[block] = {};
        for (int d = 0; d < dim; ++d) {
            for (int i = 0; i < block; ++i) dots[i] += query[d] * keys[static_cast<size_t>(j + i) * dim + d];
        }
        for (int i = 0; i < block; ++i) scores[j + i] = dots[i] * scale;
    }
    for (; j < count; ++j) {
        const float* key = keys + static_cast<size_t>(j) * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += query[d] * key[d];
        scores[j] = dot * scale;
    }
}

inline void rms_norm_rows(const float* in, float* out, int32_t num_rows, int32_t dim, float eps) {
    const float inv_dim = 1.0f / static_cast<float>(dim);
    const size_t width = dim;
    auto normalize = [&](int row, float sum, int begin) {
        const float* x = in + static_cast<size_t>(row) * width;
        float* y = out + static_cast<size_t>(row) * width;
        for (int d = begin; d < dim; ++d) sum += x[d] * x[d];
        const float scale = 1.0f / std::sqrt(sum * inv_dim + eps);
        for (int d = 0; d < dim; ++d) y[d] = x[d] * scale;
    };
    int r = 0;
#if (defined(__SSE__) || defined(_M_X64)) && FLT_EVAL_METHOD == 0 && !defined(__FMA__) && !defined(__FP_FAST_FMAF) && \
    !(defined(_MSC_VER) && defined(__AVX2__))
    for (; r <= num_rows - 4; r += 4) {
        const float* x = in + static_cast<size_t>(r) * width;
        __m128 acc = _mm_setzero_ps();
        int d = 0;
        for (; d <= dim - 4; d += 4) {
            __m128 a = _mm_loadu_ps(x + d);
            __m128 b = _mm_loadu_ps(x + d + width);
            __m128 c = _mm_loadu_ps(x + d + 2 * width);
            __m128 e = _mm_loadu_ps(x + d + 3 * width);
            _MM_TRANSPOSE4_PS(a, b, c, e);
            acc = _mm_add_ps(acc, _mm_mul_ps(a, a));
            acc = _mm_add_ps(acc, _mm_mul_ps(b, b));
            acc = _mm_add_ps(acc, _mm_mul_ps(c, c));
            acc = _mm_add_ps(acc, _mm_mul_ps(e, e));
        }
        alignas(16) float sums[4];
        _mm_store_ps(sums, acc);
        for (int i = 0; i < 4; ++i) normalize(r + i, sums[i], d);
    }
#endif
    for (; r < num_rows; ++r) normalize(r, 0.0f, 0);
}

inline void rms_norm_inplace_with_gain(float* x, const float* gain, int32_t dim, float eps) {
    float sum_sq = 0.0f;
    for (int32_t d = 0; d < dim; ++d) sum_sq += x[d] * x[d];
    const float scale = 1.0f / std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    for (int32_t d = 0; d < dim; ++d) x[d] = (x[d] * scale) * gain[d];
}

inline void rotate_half_split_inplace(float* x, const float* cos_buf, const float* sin_buf, int32_t dim) {
    const int32_t half = dim / 2;
    for (int32_t i = 0; i < half; ++i) {
        const float a = x[i];
        const float b = x[i + half];
        const float c = cos_buf[i];
        const float s = sin_buf[i];
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

inline void softmax_inplace(float* x, int32_t len) {
    float mx = x[0];
    for (int32_t i = 1; i < len; ++i) {
        if (x[i] > mx) mx = x[i];
    }
    float sum = 0.0f;
    int32_t i = 0;
#if defined(MIKIRI_MINGW_SOFTMAX)
    if (len >= 8 && detail::can_vectorize_exp()) i = detail::exp_prefix(x, len, mx, sum);
#endif
    for (; i < len; ++i) {
        float e = std::exp(x[i] - mx);
        x[i] = e;
        sum += e;
    }
    const float inv = 1.0f / sum;
    for (int32_t i = 0; i < len; ++i) x[i] *= inv;
}

// Read adjacent keys together without changing the dimension order of any dot product.
template<bool BF16>
void transpose_keys(const void* src, size_t stride, size_t count, int dim, float* dst, size_t pitch) {
    constexpr size_t bytes = BF16 ? 2 : 4;
    const auto* keys = static_cast<const uint8_t*>(src);
    auto one = [=](size_t i) {
        if constexpr (BF16) {
            uint16_t w;
            std::memcpy(&w, keys + i * bytes, bytes);
            return bf16_to_f32(w);
        } else {
            float w;
            std::memcpy(&w, keys + i * bytes, bytes);
            return w;
        }
    };
    size_t i = 0;
#if defined(__SSE2__) || defined(_M_X64)
    for (; i + 4 <= count; i += 4) {
        int d = 0;
        for (; d <= dim - 4; d += 4) {
            const auto* tile = keys + (i * stride + d) * bytes;
            auto load = [&](int r) {
                const auto* row = tile + r * stride * bytes;
                if constexpr (BF16) {
                    const __m128i v = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row));
                    return _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), v));
                } else {
                    __m128 v;
                    std::memcpy(&v, row, sizeof(v));
                    return v;
                }
            };
            __m128 a = load(0);
            __m128 b = load(1);
            __m128 c = load(2);
            __m128 e = load(3);
            _MM_TRANSPOSE4_PS(a, b, c, e);
            float* out = dst + d * pitch + i;
            _mm_storeu_ps(out, a);
            _mm_storeu_ps(out + pitch, b);
            _mm_storeu_ps(out + 2 * pitch, c);
            _mm_storeu_ps(out + 3 * pitch, e);
        }
        for (; d < dim; ++d) {
            for (int j = 0; j < 4; ++j) dst[d * pitch + i + j] = one((i + j) * stride + d);
        }
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (; i + 4 <= count; i += 4) {
        int d = 0;
        for (; d <= dim - 4; d += 4) {
            const auto* tile = keys + (i * stride + d) * bytes;
            auto load = [&](int row) {
                const auto* p = tile + row * stride * bytes;
                if constexpr (BF16) {
                    uint16x4_t x;
                    std::memcpy(&x, p, sizeof(x));
                    return vshll_n_u16(x, 16);
                } else {
                    uint32x4_t x;
                    std::memcpy(&x, p, sizeof(x));
                    return x;
                }
            };
            const auto ab = vtrnq_u32(load(0), load(1));
            const auto cd = vtrnq_u32(load(2), load(3));
            for (int j = 0; j < 2; ++j) {
                const auto a = vreinterpretq_u64_u32(ab.val[j]);
                const auto b = vreinterpretq_u64_u32(cd.val[j]);
                vst1q_f32(dst + (d+j)*pitch + i, vreinterpretq_f32_u64(vzip1q_u64(a, b)));
                vst1q_f32(dst + (d+j+2)*pitch + i, vreinterpretq_f32_u64(vzip2q_u64(a, b)));
            }
        }
        for (; d < dim; ++d) {
            for (int j = 0; j < 4; ++j) dst[d*pitch + i+j] = one((i+j)*stride + d);
        }
    }
#endif
    for (; i < count; ++i) {
        for (int d = 0; d < dim; ++d) dst[d * pitch + i] = one(i * stride + d);
    }
}

constexpr int score_block = 16;

void transposed_scores(const float* query, const float* keys, size_t stride, int count, int dim,
                       float scale, float* scores) {
    // Both spatial profiles have at least one full block. Shorter temporal windows use temporal_scores.
    // Overlap the last block to stay inside the visible window.
    for (int j = 0;; j = std::min(j + score_block, count - score_block)) {
        float dots[score_block] = {};
#if defined(__GNUC__) && __GNUC__ >= 14 && !defined(__FP_FAST_FMAF)
        // Vectorize across keys. On FMA targets this can change rounding.
#pragma GCC novector
#endif
        for (int d = 0; d < dim; ++d) {
            const float* row = keys + d * stride + j;
#if defined(__GNUC__) && __GNUC__ >= 14 && !defined(__FP_FAST_FMAF)
            // Full unrolling can leave GCC with 16 scalar accumulators.
#pragma GCC unroll 4
#endif
            for (int i = 0; i < score_block; ++i) dots[i] += query[d] * row[i];
        }
        for (int i = 0; i < score_block; ++i) scores[j + i] = dots[i] * scale;
        if (j + score_block == count) break;
    }
}

template<int Width>
void attention_value_block(const float* scores, const float* values, int stride, int count, float* out) {
    float sums[Width] = {};
#if defined(__GNUC__) && __GNUC__ >= 14
    // Vectorize across values to preserve the multiply-add order for each sum.
#pragma GCC novector
#endif
    for (int i = 0; i < count; ++i) {
        const float* v = values + static_cast<size_t>(i) * stride;
        for (int j = 0; j < Width; ++j) sums[j] += scores[i] * v[j];
    }
    std::memcpy(out, sums, sizeof(sums));
}

void attention_values(const float* scores, const float* values, int stride, int count, int dim, float* out) {
    int d = 0;
    for (; d <= dim - 32; d += 32) attention_value_block<32>(scores, values + d, stride, count, out + d);
    for (; d <= dim - 4; d += 4) attention_value_block<4>(scores, values + d, stride, count, out + d);
    for (; d < dim; ++d) attention_value_block<1>(scores, values + d, stride, count, out + d);
}

constexpr int query_block = 4;
#if defined(MIKIRI_AVX_ATTENTION)
#if defined(_MSC_VER) && !defined(__clang__)
__forceinline __m256 attention_madd(__m256 sum, __m256 x, __m256 y) {
    return _mm256_add_ps(sum, _mm256_mul_ps(x, y));
}
#else
__attribute__((target("avx2"))) inline __m256 attention_madd(__m256 sum, __m256 x, __m256 y) {
    return sum + x * y;
}
#endif

struct HistoryView {
    const uint8_t* keys;
    const uint8_t* values;
    const float* current_v;
    const uint8_t* current_k;
    int start;
    int capacity;
    int count;
    int dim;
};

#include "mikiri/core/compact_attention.hpp"

template<int Group, bool Decode>
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
void stream_attention(const HistoryView& h, const float* q, float* out, float* decoder, float scale, float* scores) {
    constexpr int rows = Decode ? 2 * Group : Group;
    constexpr int vectors = rows <= 6 ? 2 : 1;
    const int count = h.count;
    const int dim = h.dim;
    const int pitch = std::max(8, count);
    const int previous = count - 1;
    const size_t stride = static_cast<size_t>(dim) * sizeof(uint16_t);
    const float* queries[rows];
    float* result[rows];
    for (int i = 0; i < Group; ++i) {
        queries[i] = q + i * dim;
        result[i] = out + i * dim;
        if constexpr (Decode) {
            queries[i + Group] = decoder + i * dim;
            result[i + Group] = decoder + i * dim;
        }
    }
    for (int j = 0;; j = std::min(j + 8, pitch - 8)) {
        const uint8_t* src[8];
        for (int i = 0; i < 8; ++i) {
            size_t slot = static_cast<size_t>(h.start) + j + i;
            if (slot >= static_cast<size_t>(h.capacity)) slot -= h.capacity;
            if (j + i >= previous) {
                src[i] = h.current_k;
                continue;
            }
            src[i] = h.keys + slot * stride;
            _mm_prefetch(reinterpret_cast<const char*>(h.values + slot * stride), _MM_HINT_T0);
            if (previous - j - i > 8) {
                slot += 8;
                if (slot >= static_cast<size_t>(h.capacity)) slot -= h.capacity;
                _mm_prefetch(reinterpret_cast<const char*>(h.keys + slot * stride), _MM_HINT_T0);
            }
        }
        __m256 sums[rows] = {};
        for (int d = 0; d < dim; d += 8) {
            __m256i packed[4], pairs[4];
            for (int i = 0; i < 4; ++i) {
                const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src[i] + 2 * static_cast<size_t>(d)));
                const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src[i + 4] + 2 * static_cast<size_t>(d)));
                packed[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            detail::transpose_bf16_pairs(packed, pairs);
            for (int k = 0; k < 8; k += 2) {
                const auto z = _mm256_setzero_si256();
                const auto even = _mm256_castsi256_ps(_mm256_unpacklo_epi16(z, pairs[k / 2]));
                const auto odd = _mm256_castsi256_ps(_mm256_unpackhi_epi16(z, pairs[k / 2]));
                for (int i = 0; i < rows; ++i) {
                    sums[i] = attention_madd(sums[i], _mm256_broadcast_ss(queries[i] + d + k), even);
                    sums[i] = attention_madd(sums[i], _mm256_broadcast_ss(queries[i] + d + k + 1), odd);
                }
            }
        }
        for (int i = 0; i < rows; ++i) {
            float* dst = scores + static_cast<size_t>(i) * pitch + j;
            _mm256_storeu_ps(dst, _mm256_mul_ps(sums[i], _mm256_set1_ps(scale)));
        }
        if (j + 8 == pitch) break;
    }
    for (int i = 0; i < rows; ++i) softmax_inplace(scores + static_cast<size_t>(i) * pitch, count);
    for (int d = 0; d < dim; d += 8 * vectors) {
        __m256 sums[rows][vectors] = {};
        int slot = h.start;
        for (int done = 0; done < previous; slot = 0) {
            const int end = done + std::min(previous - done, h.capacity - slot);
            const auto* start = h.values + slot * stride + 2 * static_cast<size_t>(d);
            const int begin = done;
            for (; done < end; ++done) {
                const auto* src = start + static_cast<size_t>(done - begin) * stride;
                __m256 values[vectors];
                for (int k = 0; k < vectors; ++k) {
                    const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + k * 16));
                    values[k] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v), 16));
                }
                for (int i = 0; i < rows; ++i) {
                    const auto s = _mm256_broadcast_ss(scores + static_cast<size_t>(i) * pitch + done);
                    for (int k = 0; k < vectors; ++k) sums[i][k] = attention_madd(sums[i][k], s, values[k]);
                }
            }
        }
        for (int k = 0; k < vectors; ++k) {
            const auto v = _mm256_loadu_ps(h.current_v + d + k * 8);
            for (int i = 0; i < rows; ++i) {
                const auto s = _mm256_broadcast_ss(scores + static_cast<size_t>(i) * pitch + previous);
                _mm256_storeu_ps(result[i] + d + k * 8, attention_madd(sums[i][k], s, v));
            }
        }
    }
}

template<int Rows>
#if defined(_MSC_VER) && !defined(__clang__)
__declspec(noinline)
#else
__attribute__((target("avx2")))
#endif
void attention_tile(const float* q, int q_stride, const float* keys, size_t pitch,
                    const float* values, int v_stride, int count, int dim, float scale,
                    float* scores, float* out, int out_stride) {
    for (int j = 0;; j = std::min(j + 16, count - 16)) {
        __m256 lo[Rows] = {}, hi[Rows] = {};
        for (int d = 0; d < dim; ++d) {
            const float* row = keys + d * pitch + j;
            const __m256 k0 = _mm256_loadu_ps(row);
            const __m256 k1 = _mm256_loadu_ps(row + 8);
            for (int i = 0; i < Rows; ++i) {
                const __m256 x = _mm256_broadcast_ss(q + static_cast<size_t>(i) * q_stride + d);
                lo[i] = attention_madd(lo[i], x, k0);
                hi[i] = attention_madd(hi[i], x, k1);
            }
        }
        const __m256 s = _mm256_set1_ps(scale);
        for (int i = 0; i < Rows; ++i) {
            float* dst = scores + static_cast<size_t>(i) * count + j;
            _mm256_storeu_ps(dst, _mm256_mul_ps(lo[i], s));
            _mm256_storeu_ps(dst + 8, _mm256_mul_ps(hi[i], s));
        }
        if (j + 16 == count) break;
    }
    for (int i = 0; i < Rows; ++i) softmax_inplace(scores + static_cast<size_t>(i) * count, count);
    if (dim < 16) {
        for (int d = 0;; d = dim - 8) {
            __m256 sum[Rows] = {};
            for (int j = 0; j < count; ++j) {
                const __m256 v = _mm256_loadu_ps(values + static_cast<size_t>(j) * v_stride + d);
                for (int i = 0; i < Rows; ++i) {
                    const __m256 s = _mm256_broadcast_ss(scores + static_cast<size_t>(i) * count + j);
                    sum[i] = attention_madd(sum[i], s, v);
                }
            }
            for (int i = 0; i < Rows; ++i) _mm256_storeu_ps(out + static_cast<size_t>(i) * out_stride + d, sum[i]);
            if (d + 8 == dim) return;
        }
    }
    for (int d = 0;; d = std::min(d + 16, dim - 16)) {
        __m256 lo[Rows] = {}, hi[Rows] = {};
        for (int j = 0; j < count; ++j) {
            const float* row = values + static_cast<size_t>(j) * v_stride + d;
            const __m256 v0 = _mm256_loadu_ps(row);
            const __m256 v1 = _mm256_loadu_ps(row + 8);
            for (int i = 0; i < Rows; ++i) {
                const __m256 s = _mm256_broadcast_ss(scores + static_cast<size_t>(i) * count + j);
                lo[i] = attention_madd(lo[i], s, v0);
                hi[i] = attention_madd(hi[i], s, v1);
            }
        }
        for (int i = 0; i < Rows; ++i) {
            float* dst = out + static_cast<size_t>(i) * out_stride + d;
            _mm256_storeu_ps(dst, lo[i]);
            _mm256_storeu_ps(dst + 8, hi[i]);
        }
        if (d + 16 == dim) break;
    }
}
#endif

bool stream_history(const MikiriModel& model, int frames) {
#if defined(MIKIRI_AVX_ATTENTION)
    const auto& as = model.actor();
#if defined(__FMA__) || defined(__FP_FAST_FMAF) || (defined(_MSC_VER) && defined(__AVX2__))
    if (model.actor_blocks.front().temporal_qkv.dtype != DType::Quantized) return false;
#endif
    return frames == 1 && model.matrix_dtype() == DType::BF16 && as.temporal_head_dim % 16 == 0 &&
           as.temporal_heads / as.temporal_kv_heads <= query_block &&
           detail::x86_level() != detail::X86Level::baseline;
#else
    (void)model;
    (void)frames;
    return false;
#endif
}

void attend_queries(int rows, const float* q, int q_stride, const float* keys, size_t pitch,
                    const float* values, int v_stride, int count, int dim, float scale,
                    float* scores, float* out, int out_stride) {
    int i = 0;
#if defined(MIKIRI_AVX_ATTENTION)
    if (dim >= 8 && detail::x86_level() != detail::X86Level::baseline) {
        for (; i <= rows - query_block; i += query_block) {
            attention_tile<query_block>(q + static_cast<size_t>(i) * q_stride, q_stride, keys, pitch,
                                        values, v_stride, count, dim, scale, scores,
                                        out + static_cast<size_t>(i) * out_stride, out_stride);
        }
        if (i == rows) return;
        const float* tail = q + static_cast<size_t>(i) * q_stride;
        float* dst = out + static_cast<size_t>(i) * out_stride;
        switch (rows - i) {
            case 3: attention_tile<3>(tail, q_stride, keys, pitch, values, v_stride, count, dim,
                                      scale, scores, dst, out_stride); break;
            case 2: attention_tile<2>(tail, q_stride, keys, pitch, values, v_stride, count, dim,
                                      scale, scores, dst, out_stride); break;
            case 1: attention_tile<1>(tail, q_stride, keys, pitch, values, v_stride, count, dim,
                                      scale, scores, dst, out_stride); break;
        }
        return;
    }
#endif
    for (; i < rows; ++i) {
        transposed_scores(q + static_cast<size_t>(i) * q_stride, keys, pitch, count, dim, scale, scores);
        softmax_inplace(scores, count);
        attention_values(scores, values, v_stride, count, dim, out + static_cast<size_t>(i) * out_stride);
    }
}

int outcome_keys(const MikiriModel& model) {
    const ActorSpec& as = model.actor();
#if (!defined(__APPLE__) || !defined(__aarch64__)) && FLT_EVAL_METHOD == 0
    const OutcomeSpec& os = model.outcome();
    if (os.ffn_kind == "relu2" && os.width % 16 == 0 && os.ffn_width % 16 == 0 &&
        as.temporal_q_dim() % 16 == 0 && as.spatial_dim() % 16 == 0) {
        return as.tile_keys + 1;
    }
#endif
    return as.keys;
}

void spatial_attention(const ActorSpec& as, int frames, int decoder_frames, int decoder_keys,
                       bool need_actor, Workspace& ws, [[maybe_unused]] bool compact, const float* counts = nullptr) {
    float* const norm_buf = aligned_data(ws.norm_buf);
    float* const qkv_buf = aligned_data(ws.qkv_buf);
    const int keys = as.keys;
    const int heads = as.spatial_heads;
    const int dim = as.spatial_head_dim;
    const int width = as.spatial_dim();
    const int stride = counts ? 2 * width : 3 * width;
    size_t first = 0;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const int count = frames * heads;
    float* transposed = ws.head_buf.data();
    float* scores = ws.scores.data();
    for (int idx = 0; idx < count; ++idx) {
        const int bt = idx / heads;
        const int h = idx % heads;
        const size_t offset = static_cast<size_t>(bt) * keys * stride + h * dim;
        const float* k = qkv_buf + offset + (counts ? 0 : width);
        const float* v = k + width;
        transpose_keys<false>(k, stride, keys, dim, transposed, keys);
        auto attend = [&](int rows, const float* query, int pitch, float* output) {
#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
            if (compact && dim == 64 && keys >= 16 && keys <= 128 && detail::x86_level() != detail::X86Level::baseline) {
                compact_tiles(rows, query, pitch, transposed, keys, v, stride, keys, output, width);
                return;
            }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (compact && dim == 64 && keys >= 16 && keys <= 128) {
                detail::arm_queries<4>(rows, query, pitch, transposed, keys, v, stride, keys, output, width);
                return;
            }
#endif
            attend_queries(rows, query, pitch, transposed, keys, v, stride, keys, dim, scale, scores, output, width);
        };
        if (need_actor) {
            const int n = counts ? static_cast<int>(counts[bt]) : keys;
            if (n) {
                const float* q = counts ? qkv_buf + (static_cast<size_t>(frames) * keys * 2 + first) * width + h * dim
                                        : qkv_buf + offset;
                attend(n, q, counts ? width : stride, norm_buf + first * width + h * dim);
            }
            if (h == heads - 1) first += n;
        }
        if (bt >= frames - decoder_frames) {
            const size_t row = static_cast<size_t>(bt - (frames - decoder_frames)) * decoder_keys * width + h * dim;
            float* query = aligned_data(ws.out_q) + row;
            attend(decoder_keys, query, width, query);
        }
    }
}

void embed_tokens(const TensorView& cell_table, const TensorView& key_table,
                  const std::vector<float>& entry_inv_freq, const int16_t* cells, int frames,
                  const ActorSpec& as, int keys, int D, float* out_rows, float* scratch,
                  float* unchanged = nullptr, const uint8_t* prev = nullptr, const float* cached = nullptr) {
    const int half = D / 2;
    float* cos_buf = scratch;
    float* sin_buf = scratch + half;
    const float log_alpha = std::log(kAlpha);
    for (int j = 0; j < half; ++j) {
        const float angle = log_alpha * entry_inv_freq[j];
        cos_buf[j] = std::cos(angle);
        sin_buf[j] = std::sin(angle);
    }
    for (int bt = 0; bt < frames; ++bt) {
        for (int i = 0; i < keys; ++i) {
            const int k = i == keys - 1 ? as.keys - 1 : i;
            const size_t row = static_cast<size_t>(bt) * as.keys + k;
            float* dst = out_rows + (static_cast<size_t>(bt) * keys + i) * D;
            const int16_t* ids = cells + row * as.slots;
            const size_t id_bytes = static_cast<size_t>(as.slots) * sizeof(int16_t);
            const auto* prior = bt ? reinterpret_cast<const uint8_t*>(ids - static_cast<size_t>(as.keys) * as.slots)
                                   : prev ? prev + row * id_bytes : nullptr;
            const bool same = prior && std::memcmp(ids, prior, id_bytes) == 0;
            if (unchanged) unchanged[row] = same;
            if (same) {
                const float* source = bt ? dst - static_cast<size_t>(keys) * D : cached + row * D;
                std::memcpy(dst, source, static_cast<size_t>(D) * sizeof(float));
                continue;
            }
            std::memcpy(dst, key_table.f32() + static_cast<size_t>(k) * D, static_cast<size_t>(D) * sizeof(float));
#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
            if (cell_table.dtype == DType::Embedding && D % 64 == 0 && as.slots <= 128 &&
                detail::x86_level() != detail::X86Level::baseline) {
                int16_t active[128];
                int n = 0;
                for (int j = 0; j < as.slots; ++j) {
                    const int id = ids[j];
                    if (id == -1) continue;
                    if (id < 0 || id >= as.cell_vocab) throw std::runtime_error("mikiri: cell token id out of vocabulary range");
                    active[n++] = ids[j];
                }
                const auto* scale = cell_table.f32();
                const auto* data = reinterpret_cast<const int16_t*>(scale + as.cell_vocab);
                if (detail::x86_level() == detail::X86Level::avx512 && D % 128 == 0) {
                    embed512(data, scale, active, n, D, dst);
                } else embed256(data, scale, active, n, D, dst);
            } else
#endif
            for (int s = 0; s < as.slots; ++s) {
                const int id = ids[s];
                if (id == -1) continue;
                if (id < 0 || id >= as.cell_vocab) {
                    throw std::runtime_error("mikiri: cell token id out of vocabulary range");
                }
                const size_t offset = static_cast<size_t>(id) * D;
                if (cell_table.dtype == DType::Embedding) {
                    const auto* q = reinterpret_cast<const int16_t*>(cell_table.f32() + as.cell_vocab) + offset;
                    const float scale = cell_table.f32()[id];
                    for (int d = 0; d < D; ++d) dst[d] += q[d] * scale;
                } else {
                    const float* emb = cell_table.f32() + offset;
                    for (int d = 0; d < D; ++d) dst[d] += emb[d];
                }
            }
            rotate_half_split_inplace(dst, cos_buf, sin_buf, D);
        }
    }
}

void action_readout(const ActorSpec& as, const float* rows, int keys, int width, int classes,
                    const TensorView& tiles, const float* tile_bias,
                    const TensorView& global, const float* global_bias,
                    const uint8_t* mask, float masked, float* output) {
    const int tile_actions = as.tile_keys * as.tile_families;
    const float* state = rows + static_cast<size_t>(keys - 1) * width;
#if !defined(__APPLE__) || !defined(__aarch64__)
    if (width % 16 == 0) {
        const int legal = static_cast<int>(std::count_if(mask, mask + as.actions, [](uint8_t x) { return x != 0; }));
        if (legal * 8 <= as.actions) {
            std::fill_n(output, static_cast<size_t>(as.actions) * classes, masked);
            for (int a = 0; a < as.actions; ++a) {
                if (!mask[a]) continue;
                const bool tile = a < tile_actions;
                const int first = (tile ? a % as.tile_families : a - tile_actions) * classes;
                const float* x = tile ? rows + static_cast<size_t>(a / as.tile_families) * width : state;
                const float* bias = tile ? tile_bias : global_bias;
                detail::linear(1, classes, width, x, tile ? tiles : global, bias + first,
                               output + static_cast<size_t>(a) * classes, false, first);
            }
            return;
        }
    }
#endif
    linear_f32(as.tile_keys, as.tile_families * classes, width, rows, tiles, tile_bias, output);
    linear_f32(1, as.global_actions * classes, width, state, global, global_bias,
               output + static_cast<size_t>(tile_actions) * classes);
    for (int a = 0; a < as.actions; ++a) {
        if (!mask[a]) std::fill_n(output + static_cast<size_t>(a) * classes, classes, masked);
    }
}

bool readout_row(const ActorSpec& as, const uint8_t* masks, int row) {
    const int key = row % as.keys;
    const uint8_t* mask = masks + static_cast<size_t>(row / as.keys) * as.actions;
    if (key < as.tile_keys) {
        mask += key * as.tile_families;
        return std::any_of(mask, mask + as.tile_families, [](uint8_t x) { return x != 0; });
    }
    if (key != as.keys - 1) return false;
    mask += as.tile_keys * as.tile_families;
    return std::any_of(mask, mask + as.global_actions, [](uint8_t x) { return x != 0; });
}

[[maybe_unused]] int compact_readout(const ActorSpec& as, const uint8_t* masks, int rows, float* x, float* attention) {
    const int width = as.width;
    const int dim = as.spatial_dim();
    int kept = 0;
    for (int r = 0; r < rows; ++r) {
        if (!readout_row(as, masks, r)) continue;
        if (r != kept) {
            std::copy_n(x + static_cast<size_t>(r) * width, width, x + static_cast<size_t>(kept) * width);
            std::copy_n(attention + static_cast<size_t>(r) * dim, dim, attention + static_cast<size_t>(kept) * dim);
        }
        ++kept;
    }
    return kept;
}

void actor_readout(const MikiriModel& model, const float* rows, int kept, const uint8_t* legal_masks,
                   Workspace& ws, ForwardResult& out) {
    float* const norm_buf = aligned_data(ws.norm_buf);
    const ActorSpec& as = model.actor();
    const int frames_total = out.batch * out.frames;
    const int D = as.width;
    const int K = as.keys;
    const float eps = as.rms_eps;
    const int total_rows = frames_total * K;
    rms_norm_rows(rows, norm_buf, kept, D, eps);
    const float* out_gain = model.actor_output_norm.f32();
    for (int32_t r = 0; r < kept; ++r) {
        float* y = norm_buf + static_cast<size_t>(r) * D;
        for (int32_t d = 0; d < D; ++d) y[d] *= out_gain[d];
    }

    if (kept < total_rows) {
        float* y = norm_buf;
        for (int r = total_rows - 1; r >= kept; --r) {
            if (readout_row(as, legal_masks, r)) {
                --kept;
                std::copy_n(y + static_cast<size_t>(kept) * D, D, y + static_cast<size_t>(r) * D);
            }
        }
    }

    const int32_t A = as.actions;
    out.logits.resize(static_cast<size_t>(frames_total) * A);
    out.probabilities.resize(static_cast<size_t>(frames_total) * A);

    const float* tile_b = model.actor_readout_tile_b.f32();
    const float* glob_b = model.actor_readout_global_b.f32();
    for (int32_t bt = 0; bt < frames_total; ++bt) {
        const float* frame_rows = norm_buf + static_cast<size_t>(bt) * K * D;
        float* frame_logits = out.logits.data() + static_cast<size_t>(bt) * A;
        const uint8_t* mask = legal_masks + static_cast<size_t>(bt) * A;
        action_readout(as, frame_rows, K, D, 1, model.actor_readout_tile_w, tile_b,
                       model.actor_readout_global_w, glob_b, mask, MASKED_LOGIT, frame_logits);
        float* frame_probs = out.probabilities.data() + static_cast<size_t>(bt) * A;
        float mx = -1.0e30f;
        for (int32_t a = 0; a < A; ++a) {
            if (mask[a] && frame_logits[a] > mx) mx = frame_logits[a];
        }
        float sum = 0.0f;
        for (int32_t a = 0; a < A; ++a) {
            if (mask[a]) {
                float e = std::exp(frame_logits[a] - mx);
                frame_probs[a] = e;
                sum += e;
            } else {
                frame_probs[a] = 0.0f;
            }
        }
        const float inv = 1.0f / sum;
        for (int32_t a = 0; a < A; ++a) frame_probs[a] *= inv;
    }
}

void outcome_readout(const MikiriModel& model, const uint8_t* legal_masks, Workspace& ws, ForwardResult& out) {
    float* const norm_buf = aligned_data(ws.norm_buf);
    const ActorSpec& as = model.actor();
    const OutcomeSpec& os = model.outcome();
    const RiichiSpec& rs = model.riichi();
    const int frames_total = out.batch * out.frames;
    const int D_o = os.width;
    const int K = outcome_keys(model);
    const float eps = as.rms_eps;
    const int total_rows = frames_total * K;
    rms_norm_rows(ws.out_rows.data(), norm_buf, total_rows, D_o, eps);
    const float* gain = model.outcome_output_norm.f32();
    for (int32_t r = 0; r < total_rows; ++r) {
        float* y = norm_buf + static_cast<size_t>(r) * D_o;
        for (int32_t d = 0; d < D_o; ++d) y[d] *= gain[d];
    }

    const int32_t C_e = os.ending_classes;
    const int32_t A = as.actions;
    const int32_t tile_keys = as.tile_keys;
    const int32_t opp = os.opponents;
    const int32_t d_cls = os.tile_danger_classes;
    const int32_t ot = opp * d_cls;
    const int32_t phys = rs.physical_tiles;

    out.has_outcome = true;
    out.ending_classes = C_e;
    out.physical_tiles = phys;
    out.opponents = opp;
    out.tile_danger_classes = d_cls;
    out.outcome_action_probs.resize(static_cast<size_t>(frames_total) * A * C_e);
    out.outcome_value_probs.resize(static_cast<size_t>(frames_total) * os.value_bins);
    out.outcome_temperature.resize(frames_total);
    out.outcome_tile_danger.resize(static_cast<size_t>(frames_total) * phys * ot);

    const float* tb = model.outcome_readout_tile_b.f32();
    const float* gb = model.outcome_readout_global_b.f32();
    const float* db = model.outcome_tile_danger_b.f32();

    for (int32_t bt = 0; bt < frames_total; ++bt) {
        const float* frame_rows = norm_buf + static_cast<size_t>(bt) * K * D_o;
        const float* state = frame_rows + static_cast<size_t>(K - 1) * D_o;
        float* value = out.outcome_value_probs.data() + static_cast<size_t>(bt) * os.value_bins;
        linear_f32(1, os.value_bins, D_o, state, model.outcome_value_w, model.outcome_value_b.f32(), value, false);
        softmax_inplace(value, os.value_bins);
        float raw;
        linear_f32(1, 1, D_o, state, model.outcome_temperature_w, model.outcome_temperature_b.f32(), &raw, false);
        out.outcome_temperature[bt] = os.temperature_unit * std::exp(raw);
        float* act_dst = out.outcome_action_probs.data() + static_cast<size_t>(bt) * A * C_e;
        const uint8_t* mask = legal_masks + static_cast<size_t>(bt) * A;
        action_readout(as, frame_rows, K, D_o, C_e, model.outcome_readout_tile_w, tb,
                       model.outcome_readout_global_w, gb, mask, 0.0f, act_dst);
        for (int32_t a = 0; a < A; ++a) {
            if (mask[a]) softmax_inplace(act_dst + static_cast<size_t>(a) * C_e, C_e);
        }

        linear_f32(tile_keys, 2 * ot, D_o, frame_rows, model.outcome_tile_danger_w, db, ws.out_head.data(), false);
        float* danger_dst = out.outcome_tile_danger.data() + static_cast<size_t>(bt) * phys * ot;
        for (int32_t tk = 0; tk < tile_keys; ++tk) {
            const float* src = ws.out_head.data() + static_cast<size_t>(tk) * (2 * ot);
            float* dst = danger_dst + static_cast<size_t>(tk) * ot;
            std::memcpy(dst, src, static_cast<size_t>(ot) * sizeof(float));
            for (int32_t o = 0; o < opp; ++o) softmax_inplace(dst + static_cast<size_t>(o) * d_cls, d_cls);
        }
        for (size_t ri = 0; ri < rs.red_tile_rows.size(); ++ri) {
            const int32_t row = rs.red_tile_rows[ri];
            const float* src = ws.out_head.data() + static_cast<size_t>(row) * (2 * ot) + ot;
            float* dst = danger_dst + static_cast<size_t>(tile_keys + static_cast<int32_t>(ri)) * ot;
            std::memcpy(dst, src, static_cast<size_t>(ot) * sizeof(float));
            for (int32_t o = 0; o < opp; ++o) softmax_inplace(dst + static_cast<size_t>(o) * d_cls, d_cls);
        }
    }
}

}  // namespace

RingHistory::RingHistory(const MikiriModel& model)
    : spec_(model.actor()), dtype_(model.matrix_dtype()), identity_(model.identity()) {}

RingHistory::RingHistory(const MikiriModel& model, uint8_t* storage, size_t size, int64_t position,
                         const uint8_t model_sha256[32])
    : RingHistory(model) {
    if (!model_sha256 || std::memcmp(model_sha256, identity_.data(), identity_.size()) != 0) {
        throw std::runtime_error("mikiri: external ring belongs to a different model");
    }
    if (size != storage_bytes() || (size && !storage)) {
        throw std::runtime_error("mikiri: external ring storage byte size mismatch");
    }
    if (position < 0) throw std::runtime_error("mikiri: negative ring position");
    data_ = storage;
    position_ = position;
}

RingHistory::RingHistory(const RingHistory& other)
    : spec_(other.spec_), dtype_(other.dtype_), position_(other.position_), identity_(other.identity_) {
    if (valid_length()) {
        allocate_storage();
        std::memcpy(data_, other.data_, storage_bytes());
    }
}

RingHistory::RingHistory(RingHistory&& other) noexcept {
    *this = std::move(other);
}

RingHistory& RingHistory::operator=(RingHistory&& other) noexcept {
    if (this == &other) return *this;
    spec_ = other.spec_;
    dtype_ = other.dtype_;
    identity_ = other.identity_;
    owned_ = std::move(other.owned_);
    data_ = std::exchange(other.data_, nullptr);
    position_ = std::exchange(other.position_, 0);
    return *this;
}

void RingHistory::allocate_storage() {
    owned_.resize(storage_bytes());
    data_ = owned_.data();
}

void RingHistory::reset() {
    position_ = 0;
}

int32_t RingHistory::valid_length() const {
    return static_cast<int32_t>(std::min<int64_t>(position_, spec_.ring_capacity()));
}

size_t RingHistory::slot_bytes() const {
    return spec_.temporal_head_dim * (dtype_ == DType::BF16 ? sizeof(uint16_t) : sizeof(float));
}

size_t RingHistory::storage_bytes() const {
    return packed_bytes(spec_.ring_capacity());
}

// Before wraparound each stream has a contiguous live prefix. The rest may
// still contain bytes from an earlier hand and never leaves the process.
size_t RingHistory::packed_bytes(int64_t position) const {
    return slot_bytes() * spec_.layers * 2 * spec_.kv_streams() *
           std::min<int64_t>(position, spec_.ring_capacity());
}

namespace {
void copy_live_slots(uint8_t* dst, const uint8_t* src, size_t bytes, size_t dst_stride, size_t src_stride) {
    const size_t live = std::min(dst_stride, src_stride);
    if (!bytes) return;
    if (dst_stride == src_stride) {
        std::memcpy(dst, src, bytes);
        return;
    }
    for (size_t i = 0; i < bytes / live; ++i) {
        std::memcpy(dst + i * dst_stride, src + i * src_stride, live);
    }
}
}  // namespace

void RingHistory::pack(uint8_t* dst) const {
    copy_live_slots(dst, data_, packed_bytes(position_), slot_bytes() * valid_length(),
                    slot_bytes() * spec_.ring_capacity());
}

void RingHistory::unpack(const uint8_t* src, int64_t position) {
    if (!data_ && packed_bytes(position)) allocate_storage();
    position_ = position;
    copy_live_slots(data_, src, packed_bytes(position_), slot_bytes() * spec_.ring_capacity(),
                    slot_bytes() * valid_length());
}

size_t RingHistory::byte_offset(int32_t layer, int32_t is_val, int32_t stream, int32_t slot) const {
    const size_t streams = static_cast<size_t>(spec_.kv_streams());
    const size_t cap = static_cast<size_t>(spec_.ring_capacity());
    return ((((static_cast<size_t>(layer) * 2u + static_cast<size_t>(is_val)) * streams +
              static_cast<size_t>(stream)) * cap + static_cast<size_t>(slot)) * slot_bytes());
}

void RingHistory::write_kv(int32_t layer, int32_t stream, int32_t slot, int32_t count,
                           const uint8_t* keys, const uint8_t* values) {
    const size_t bytes = count * slot_bytes();
    std::memcpy(data_ + byte_offset(layer, 0, stream, slot), keys, bytes);
    std::memcpy(data_ + byte_offset(layer, 1, stream, slot), values, bytes);
}

void RingHistory::read_kv(int32_t layer, int32_t stream, int32_t slot, int32_t count,
                          float* k_out, float* v_out, size_t pitch) const {
    const size_t hd = static_cast<size_t>(count) * spec_.temporal_head_dim;
    const size_t k_off = byte_offset(layer, 0, stream, slot);
    const size_t v_off = byte_offset(layer, 1, stream, slot);
    const int dim = spec_.temporal_head_dim;
    const auto* keys = data_ + k_off;
    const auto* values = data_ + v_off;
    if (dtype_ == DType::BF16) {
        auto unpack = [hd](const uint8_t* src, float* dst) {
            for (size_t d = 0; d < hd; ++d) {
                uint16_t v;
                std::memcpy(&v, src + d * sizeof(v), sizeof(v));
                dst[d] = bf16_to_f32(v);
            }
        };
        if (pitch) transpose_keys<true>(keys, dim, count, dim, k_out, pitch);
        else unpack(keys, k_out);
        unpack(values, v_out);
    } else {
        if (pitch) transpose_keys<false>(keys, dim, count, dim, k_out, pitch);
        else std::memcpy(k_out, keys, hd * sizeof(float));
        std::memcpy(v_out, values, hd * sizeof(float));
    }
}

void RingHistory::advance_counters(int32_t steps) {
    position_ += steps;
}

MikiriRunner::MikiriRunner(std::shared_ptr<const MikiriModel> model) : model_(std::move(model)) {
    if (!model_) throw std::runtime_error("mikiri: MikiriRunner requires a non-null model");
}

void MikiriRunner::advance(
    RingHistory& ring,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    const RingHistory* read_ptr = &ring;
    RingHistory* write_ptr = &ring;
    run_batch_impl(1, &read_ptr, &write_ptr, cells, legal_masks, frames, with_outcome, ws, out);
}

void MikiriRunner::probe(
    const RingHistory& parent,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    const RingHistory* read_ptr = &parent;
    RingHistory* write_ptr = nullptr;
    run_batch_impl(1, &read_ptr, &write_ptr, cells, legal_masks, frames, with_outcome, ws, out);
}

void MikiriRunner::advance_batch(
    const std::vector<RingHistory*>& rings,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t frames,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out
) const {
    if (rings.empty()) throw std::runtime_error("mikiri: advance_batch requires at least one ring");
    std::vector<const RingHistory*> read_ptrs(rings.size());
    for (size_t i = 0; i < rings.size(); ++i) {
        if (!rings[i]) throw std::runtime_error("mikiri: null ring in advance_batch");
        read_ptrs[i] = rings[i];
    }
    run_batch_impl(
        static_cast<int32_t>(rings.size()), read_ptrs.data(), rings.data(),
        cells, legal_masks, frames, with_outcome, ws, out
    );
}

void MikiriRunner::temporal_attention(
    int32_t B, int32_t T, const RingHistory* const* rings, int32_t layer,
    int32_t first_actor, int32_t first_decoder, int32_t kv_only_rows, Workspace& ws
) const {
    float* const norm_buf = aligned_data(ws.norm_buf);
    float* const qkv_buf = aligned_data(ws.qkv_buf);
    const ActorSpec& as = model_->actor();
    const int decoder_keys = first_decoder < T ? outcome_keys(*model_) : as.keys;
    const int dim = as.temporal_head_dim;
    const int group = as.temporal_heads / as.temporal_kv_heads;
    const int q_dim = as.temporal_q_dim();
    const int kv_dim = as.temporal_kv_dim();
    const int stride = q_dim + 2 * kv_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const int streams = as.kv_streams();
    const int count = B * streams;
#if defined(__FMA__) || defined(__ARM_FEATURE_FMA) || defined(__FP_FAST_FMAF) || \
    (defined(_MSC_VER) && defined(__AVX2__)) || (!defined(MIKIRI_AVX_ATTENTION) && !defined(__wasm__))
#if defined(MIKIRI_AVX_ATTENTION)
    const bool reuse_keys = T >= 8 || (model_->actor_blocks[layer].temporal_qkv.dtype == DType::Quantized &&
                                      dim >= 16 && detail::x86_level() != detail::X86Level::baseline);
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const bool reuse_keys = T >= 8 || (dim == 64 && model_->actor_blocks[layer].temporal_qkv.dtype == DType::Quantized);
#else
    const bool reuse_keys = T >= 8;
#endif
#else
    const size_t queries = static_cast<size_t>(T - first_actor) + (T - first_decoder);
    bool reuse_keys = queries >= 8 || (queries * group >= 3 && dim >= 16);
#if defined(MIKIRI_AVX_ATTENTION)
    if (dim >= 8 && detail::x86_level() != detail::X86Level::baseline) reuse_keys = true;
#endif
#endif
    float* keys = aligned_data(ws.temp_k);
    float* values = aligned_data(ws.temp_v);
    float* scores = ws.scores.data();
#if defined(MIKIRI_AVX_ATTENTION)
    const bool stream_ring = stream_history(*model_, T);
#endif
    const int first_key = std::max(0, first_actor - as.ring_capacity());
    const int history_needed = std::max(0, as.ring_capacity() - first_actor);
    for (int idx = 0; idx < count; ++idx) {
        const int b = idx / streams;
        const int stream = idx % streams;
        const int k = stream / as.temporal_kv_heads;
        const int m = stream % as.temporal_kv_heads;
        const int dk = k == as.keys - 1 ? decoder_keys - 1 : k;
        const bool decode = k < decoder_keys - 1 || k == as.keys - 1;
        const RingHistory& ring = *rings[b];
        const int previous = std::min(ring.valid_length(), history_needed);
#if defined(MIKIRI_AVX_ATTENTION)
        if (stream_ring && previous) {
            const size_t row = static_cast<size_t>(b) * as.keys + k;
            const float* current = qkv_buf + row * stride + q_dim + m * dim;
            auto* tmp = reinterpret_cast<uint8_t*>(keys);
            for (int d = 0; d < dim; ++d) {
                std::memcpy(tmp + static_cast<size_t>(d) * 2, reinterpret_cast<const uint8_t*>(current + d) + 2, 2);
            }
            const int cap = as.ring_capacity();
            const HistoryView history{
                ring.data_ + ring.byte_offset(layer, 0, stream, 0),
                ring.data_ + ring.byte_offset(layer, 1, stream, 0),
                current + kv_dim, tmp, static_cast<int>((ring.position() - previous) % cap), cap, previous + 1, dim,
            };
            const int offset = m * group * dim;
            const float* query = qkv_buf + row * stride + offset;
            float* dst = norm_buf + row * q_dim + offset;
#if defined(__GNUC__) || defined(__clang__)
            if (group == 3 && dim == 64 && history.count <= 128 && (history.start == 0 || previous == cap) &&
                model_->actor_blocks[layer].temporal_qkv.dtype == DType::Quantized) {
                float* decoder = nullptr;
                if (first_decoder == 0 && decode) {
                    const size_t dec = static_cast<size_t>(b) * decoder_keys + dk;
                    decoder = aligned_data(ws.out_q) + dec * q_dim + offset;
                }
                if (stream + 1 < streams) {
                    const auto* next_k = history.keys + static_cast<size_t>(cap) * 128;
                    const auto* next_v = history.values + static_cast<size_t>(cap) * 128;
                    for (int off = 0; off < std::min(previous, 12) * 128; off += 64) {
                        _mm_prefetch(reinterpret_cast<const char*>(next_k + off), _MM_HINT_T0);
                        _mm_prefetch(reinterpret_cast<const char*>(next_v + off), _MM_HINT_T0);
                    }
                }
                if (detail::x86_level() == detail::X86Level::avx512) {
                    if (decoder) compact_stream_full<6>(history, query, dst, decoder);
                    else compact_stream_full<3>(history, query, dst, nullptr);
                } else {
                    compact_stream(history, query, dst);
                    if (decoder) compact_stream(history, decoder, decoder);
                }
                continue;
            }
#endif
            const auto run = [&](auto size) {
                constexpr int heads = decltype(size)::value;
                if (first_decoder == 0 && decode) {
                    const size_t dec = static_cast<size_t>(b) * decoder_keys + dk;
                    float* decoder = aligned_data(ws.out_q) + dec * q_dim + offset;
                    stream_attention<heads, true>(history, query, dst, decoder, scale, scores);
                } else {
                    stream_attention<heads, false>(history, query, dst, nullptr, scale, scores);
                }
            };
            switch (group) {
                case 1: run(std::integral_constant<int, 1>{}); break;
                case 2: run(std::integral_constant<int, 2>{}); break;
                case 3: run(std::integral_constant<int, 3>{}); break;
                case 4: run(std::integral_constant<int, 4>{}); break;
            }
            continue;
        }
#endif
        const size_t span = static_cast<size_t>(previous) + (T - first_key);
        const bool transpose = reuse_keys && span >= score_block && as.window >= score_block;
        float* transposed = transpose ? aligned_data(ws.head_buf) : nullptr;
        const bool direct = transpose && static_cast<size_t>(previous) + (first_actor - first_key) + 1 >= score_block;
        const size_t pitch = direct ? span : 0;
        if (previous) {
            const int start = static_cast<int>((ring.position() - previous) % as.ring_capacity());
            const int n = std::min(previous, as.ring_capacity() - start);
            ring.read_kv(layer, stream, start, n, direct ? transposed : keys, values, pitch);
            if (n < previous) {
                const size_t off = static_cast<size_t>(n) * dim;
                ring.read_kv(layer, stream, 0, previous - n, direct ? transposed + n : keys + off,
                             values + off, pitch);
            }
        }
        const size_t row0 = static_cast<size_t>(b) * T * as.keys + k;
        for (int t = first_key; t < T; ++t) {
            const size_t row = row0 + static_cast<size_t>(t) * as.keys;
            const size_t key = row < static_cast<size_t>(kv_only_rows) ? row * (2 * kv_dim) : row * stride + q_dim;
            const float* src = qkv_buf + key + m * dim;
            const size_t dst = (static_cast<size_t>(previous) + (t - first_key)) * dim;
            std::memcpy(keys + dst, src, dim * sizeof(float));
            std::memcpy(values + dst, src + kv_dim, dim * sizeof(float));
        }
        if (transpose) {
            const size_t begin = direct ? previous : 0;
            transpose_keys<false>(keys + begin * dim, dim, span - begin, dim, transposed + begin, span);
        }
        for (int t = first_actor; t < T; ++t) {
            const size_t end = static_cast<size_t>(previous) + (t - first_key) + 1;
            const int length = static_cast<int>(std::min<size_t>(end, as.window));
            const size_t begin = (end - length) * dim;
            const size_t row = row0 + static_cast<size_t>(t) * as.keys;
            const float* actor_q = qkv_buf + row * stride;
            float* actor_out = norm_buf + (row - first_actor * as.keys) * q_dim;
            float* decoder = nullptr;
            if (t >= first_decoder && decode) {
                const size_t dec = (static_cast<size_t>(b) * T + t - first_decoder) * decoder_keys + dk;
                decoder = aligned_data(ws.out_q) + dec * q_dim;
            }
            const int offset = m * group * dim;
#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
            if (transpose && dim == 64 && length >= 16 && length <= 128 &&
                model_->actor_blocks[layer].temporal_qkv.dtype == DType::Quantized &&
                detail::x86_level() != detail::X86Level::baseline) {
                const float* block = transposed + (end - length);
                if (decoder && group == 3 && detail::x86_level() == detail::X86Level::avx512) {
                    compact_tiles_wide<6, 2>(6, actor_q + offset, dim, block, span, values + begin, dim, length,
                                             actor_out + offset, dim, decoder + offset);
                } else {
                    compact_tiles(group, actor_q + offset, dim, block, span, values + begin, dim, length, actor_out + offset, dim);
                    if (decoder) {
                        compact_tiles(group, decoder + offset, dim, block, span, values + begin, dim, length, decoder + offset, dim);
                    }
                }
                continue;
            }
#endif
#if defined(__aarch64__) && defined(__ARM_NEON)
            if (transpose && dim == 64 && length >= 16 && length <= 128 && group == 3 &&
                model_->actor_blocks[layer].temporal_qkv.dtype == DType::Quantized) {
                const float* block = transposed + (end - length);
                detail::arm_queries<3>(group, actor_q + offset, dim, block, span, values + begin, dim, length,
                                       actor_out + offset, dim);
                if (decoder) {
                    detail::arm_queries<3>(group, decoder + offset, dim, block, span, values + begin, dim, length,
                                           decoder + offset, dim);
                }
                continue;
            }
#endif
            auto attend = [&](const float* query, float* out) {
                if (transpose && length >= score_block) {
                    attend_queries(group, query + offset, dim, transposed + (end - length), span,
                                   values + begin, dim, length, dim, scale, scores, out + offset, dim);
                    return;
                }
                for (int h = m * group; h < (m + 1) * group; ++h) {
                    temporal_scores(query + h * dim, keys + begin, length, dim, scale, scores);
                    softmax_inplace(scores, length);
                    attention_values(scores, values + begin, dim, length, dim, out + h * dim);
                }
            };
            attend(actor_q, actor_out);
            if (decoder) attend(decoder, decoder);
        }
    }
}

void MikiriRunner::run_batch_impl(
    int32_t B,
    const RingHistory* const* read_rings,
    RingHistory* const* write_rings,
    const int16_t* cells,
    const uint8_t* legal_masks,
    int32_t T,
    bool with_outcome,
    Workspace& ws,
    ForwardResult& out,
    bool last_only
) const {
    if (last_only && B != 1) throw std::runtime_error("mikiri: session requires a single ring");
    if (B <= 0 || T <= 0) throw std::runtime_error("mikiri: batch and frames must be positive");
    if (!cells || !legal_masks) throw std::runtime_error("mikiri: null cells or legal masks");
#if defined(__APPLE__) && defined(__aarch64__) && (!defined(MIKIRI_ACCELERATE) || MIKIRI_ACCELERATE)
    last_only = false;
#endif
    if (with_outcome && !model_->has_outcome()) {
        throw std::runtime_error("mikiri: with_outcome=true requested on an actor-only model");
    }

    const ActorSpec& as = model_->actor();
    const int32_t K = as.keys;
    const int32_t D = as.width;
    const int32_t L = as.layers;
    const int32_t W = as.window;
    const int32_t ring_cap = as.ring_capacity();
    const int32_t t_heads = as.temporal_heads;
    const int32_t t_kv = as.temporal_kv_heads;
    const int32_t t_hd = as.temporal_head_dim;
    const int32_t t_q_dim = as.temporal_q_dim();
    const int32_t t_kv_dim = as.temporal_kv_dim();
    const int32_t t_qkv_dim = t_q_dim + 2 * t_kv_dim;
    const int32_t s_heads = as.spatial_heads;
    const int32_t s_hd = as.spatial_head_dim;
    const int32_t s_dim = as.spatial_dim();
    const int32_t s_qkv_dim = 3 * s_dim;
    const int32_t ffn_dim = as.ffn_width;
    const float eps = as.rms_eps;
    constexpr auto max_rows = std::numeric_limits<int32_t>::max();
    if (T > max_rows / B / std::max(K, s_heads) || B > max_rows / as.kv_streams()) {
        throw std::runtime_error("mikiri: batch has too many rows");
    }
    const int32_t frames_total = B * T;
    const int32_t total_rows = frames_total * K;
    const int32_t results = last_only ? 1 : frames_total;
    const int32_t result_rows = results * K;
    const int32_t first_result = frames_total - results;
    const size_t row_offset = static_cast<size_t>(first_result) * K;
    const uint8_t* masks = legal_masks + static_cast<size_t>(first_result) * as.actions;
    const bool idle = last_only && masks[as.actions - 1];
    const OutcomeSpec& os = model_->outcome();
    const int32_t D_o = os.width;
    const int32_t F_o = os.ffn_width;
    const int K_o = with_outcome ? outcome_keys(*model_) : K;
    const int decoder_rows = results * K_o;

    bool any_write = false;
    for (int b = 0; b < B; ++b) {
        if (!read_rings[b]) throw std::runtime_error("mikiri: null read ring");
        if (read_rings[b]->identity() != model_->identity()) {
            throw std::runtime_error("mikiri: ring belongs to a different model");
        }
        const bool write = write_rings && write_rings[b];
        const int64_t remaining = std::numeric_limits<int64_t>::max() - read_rings[b]->position();
        if (remaining < frames_total) {
            int64_t steps = write ? T : T - 1;
            if (write) {
                for (int i = 0; i < b; ++i) if (write_rings[i] == write_rings[b]) steps += T;
            }
            if (remaining < steps) throw std::runtime_error("mikiri: ring position overflow");
        }
        any_write |= write;
    }
    for (int bt = 0; bt < frames_total; ++bt) {
        const uint8_t* mask = legal_masks + static_cast<size_t>(bt) * as.actions;
        if (std::none_of(mask, mask + as.actions, [](uint8_t x) { return x != 0; })) {
            throw std::runtime_error("mikiri: legal mask has no legal action");
        }
    }
    if (any_write && ring_cap) {
        for (int b = 0; b < B; ++b) {
            if (write_rings[b] && !write_rings[b]->data_) write_rings[b]->allocate_storage();
        }
    }

    const bool stream_ring = stream_history(*model_, T);
    const size_t stream_elements = (stream_ring ? 1 : static_cast<size_t>(ring_cap) + T) * t_hd;
    const int score_rows = stream_ring && with_outcome
        ? std::max(query_block, 2 * (t_heads / t_kv)) : query_block;
    const size_t spatial_elements = static_cast<size_t>(K) * s_hd;
    ws.rows.resize(static_cast<size_t>(total_rows) * D);
    const size_t norm_size = static_cast<size_t>(total_rows) * std::max({D, t_q_dim, s_dim});
    const size_t hidden_size = static_cast<size_t>(total_rows) * std::max({ffn_dim, t_qkv_dim, s_qkv_dim});
    const size_t decoder_size = with_outcome ? static_cast<size_t>(decoder_rows) : 0;
    const size_t decoder_ffn = decoder_size * F_o * (os.ffn_kind == "swiglu" ? 2 : 1);
    ws.norm_buf.resize(std::max(norm_size, decoder_size * D_o) + scratch_padding);
    ws.qkv_buf.resize(std::max(hidden_size, decoder_ffn) + scratch_padding);
    ws.temp_k.resize(stream_elements + scratch_padding);
    ws.temp_v.resize(stream_elements + scratch_padding);
    ws.scores.resize(static_cast<size_t>(score_rows) * std::max(W, K));
    ws.head_buf.resize(std::max<size_t>(std::max(D, D_o), std::max(stream_elements + scratch_padding, spatial_elements)));

    const int live = any_write ? std::min(T, ring_cap) : 0;
    const bool bf16 = model_->matrix_dtype() == DType::BF16;
    const size_t slot_bytes = read_rings[0]->slot_bytes();
    const size_t chunk_bytes = live * slot_bytes;
    const int streams = as.kv_streams();
    const size_t staging = static_cast<size_t>(L) * B * streams * (chunk_bytes / sizeof(float));
    ws.tap_temporal_k.resize(staging);
    ws.tap_temporal_v.resize(staging);
    auto* staged_k = reinterpret_cast<uint8_t*>(ws.tap_temporal_k.data());
    auto* staged_v = reinterpret_cast<uint8_t*>(ws.tap_temporal_v.data());

    const auto& entry = model_->actor_blocks.front().pre_spatial_qkv;
    bool reusable = entry.dtype == DType::Quantized;
#if defined(MIKIRI_AVX_ATTENTION) && !defined(__FMA__) && !defined(__FP_FAST_FMAF) && FLT_EVAL_METHOD == 0
    if (D % 16 == 0 && s_qkv_dim % 4 == 0 && detail::x86_level() != detail::X86Level::baseline) {
        reusable = true;
    }
#endif
    bool remember = reusable && frames_total == 1;
#if defined(MIKIRI_AVX_ATTENTION)
    if (remember && (_mm_getcsr() & 0xe040u)) remember = false;
#endif
    const auto& identity = model_->identity();
    const size_t cell_bytes = static_cast<size_t>(K) * as.slots * sizeof(int16_t);
    const size_t tag_size = (identity.size() + cell_bytes + sizeof(float) - 1) / sizeof(float);
    const size_t entry_size = static_cast<size_t>(K) * (static_cast<size_t>(D) + s_qkv_dim);
    auto& tags = ws.tap_spatial_k;
    auto& entries = ws.tap_spatial_v;
    const uint8_t* prev = nullptr;
    if (remember && tags.size() == tag_size && entries.size() == entry_size &&
        !std::memcmp(tags.data(), identity.data(), identity.size())) {
        prev = reinterpret_cast<const uint8_t*>(tags.data()) + identity.size();
    }
    float* unchanged = nullptr;
    if (reusable && (frames_total > 1 || prev)) {
        ws.ffn_buf.resize(total_rows);
        unchanged = ws.ffn_buf.data();
    }
    embed_tokens(model_->actor_embed_cell, model_->actor_embed_key, model_->actor_entry_inv_freq,
                 cells, frames_total, as, K, D, ws.rows.data(), ws.head_buf.data(), unchanged, prev, entries.data());
    if (with_outcome) {
        ws.out_rows.resize(decoder_size * D_o);
        ws.out_q.resize(decoder_size * std::max(t_q_dim, s_dim) + scratch_padding);
        embed_tokens(model_->outcome_embed_cell, model_->outcome_embed_key, model_->outcome_entry_inv_freq,
                     cells + row_offset * as.slots, results, as, K_o, D_o, ws.out_rows.data(), ws.head_buf.data());
    }

    float* const norm_buf = aligned_data(ws.norm_buf);
    float* const qkv_buf = aligned_data(ws.qkv_buf);
    float* const out_q = with_outcome ? aligned_data(ws.out_q) : nullptr;

    const int half = t_hd / 2;
    const size_t danger = with_outcome ? static_cast<size_t>(as.tile_keys) * 2 * os.opponents * os.tile_danger_classes : 0;
    ws.out_head.resize(std::max(static_cast<size_t>(frames_total) * t_hd, danger));
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            const float pos = static_cast<float>(read_rings[b]->position() + t);
            float* cs = ws.out_head.data() + (static_cast<size_t>(b) * T + t) * t_hd;
            for (int j = 0; j < half; ++j) {
                const float angle = pos * model_->temporal_rope_inv_freq[j];
                cs[j] = std::cos(angle);
                cs[j + half] = std::sin(angle);
            }
        }
    }

    const int peel = static_cast<int>((4 - row_offset % 4) % 4);
    auto project = [&](int rows, int n, int k, const float* x, const TensorView& w, float* y,
                       bool add = false, const float* bias = nullptr, float* relu_scratch = nullptr) {
        if (peel && rows == result_rows && (k % 16 || (add && bias))) {
            const size_t tile_size = static_cast<size_t>(4) * n;
            const size_t needed = tile_size + static_cast<size_t>(4) * k;
            if (ws.head_buf.size() < needed) ws.head_buf.resize(needed);
            float* tmp = ws.head_buf.data();
            float* padded = tmp + tile_size;
            const size_t skip = static_cast<size_t>(4 - peel);
            std::fill_n(padded, skip * k, 0.0f);
            std::copy_n(x, static_cast<size_t>(peel) * k, padded + skip * k);
            if (add) {
                std::fill_n(tmp, skip * n, 0.0f);
                std::copy_n(y, static_cast<size_t>(peel) * n, tmp + skip * n);
            }
            linear_f32(4, n, k, padded, w, bias, tmp, add);
            std::copy_n(tmp + skip * n, static_cast<size_t>(peel) * n, y);
            x += static_cast<size_t>(peel) * k;
            y += static_cast<size_t>(peel) * n;
            rows -= peel;
        }
        detail::linear(rows, n, k, x, w, bias, y, add, -1, relu_scratch);
    };
    auto norm_project = [&](int rows, int n, int k, const float* x, float* norm, const TensorView& w,
                            float* y, int first = -1) {
        if (w.dtype == DType::Quantized) {
            detail::project(rows, n, k, x, w, nullptr, y, false, first, nullptr, eps);
        } else {
            rms_norm_rows(x, norm, rows, k, eps);
            if (first >= 0) detail::linear(rows, n, k, norm, w, nullptr, y, false, first);
            else project(rows, n, k, norm, w, y);
        }
    };
    auto relu2_ffn = [&](int rows, int width, int ffn, float* x, float* norm, float* h,
                         const TensorView& up, const TensorView& down) {
        norm_project(rows, ffn, width, x, norm, up, h);
        relu_squared(h, static_cast<size_t>(rows) * ffn);
        project(rows, width, ffn, h, down, x, true, nullptr, norm);
    };
    auto actor_ffn = [&](float* x, int rows, const TensorView& up, const TensorView& down) {
        relu2_ffn(rows, D, static_cast<int>(up.shape[0]), x, norm_buf, qkv_buf, up, down);
    };

    auto head_norm = [&](float* x, const float* gain, int dim, float e) {
#if defined(MIKIRI_AVX_ATTENTION) && (defined(__GNUC__) || defined(__clang__))
        if (dim == 64 && model_->actor_embed_cell.dtype == DType::Embedding &&
            detail::x86_level() != detail::X86Level::baseline) {
            return compact_gain64(x, gain, e);
        }
#endif
        rms_norm_inplace_with_gain(x, gain, dim, e);
    };

    int readout_rows = result_rows;
    auto spatial = [&](float* x, int frames, const TensorView& qkv_w, const TensorView& q_norm,
                       const TensorView& k_norm, const TensorView& out_w, int decoder_frames, bool final = false) {
        const bool need_actor = !final || !idle;
        const int rows = frames * K;
        if (final && qkv_w.dtype == DType::Quantized && s_dim % 16 == 0) {
            norm_project(rows, 2 * s_dim, D, x, norm_buf, qkv_w, qkv_buf, s_dim);
            for (int r = 0; r < rows; ++r) {
                float* key = qkv_buf + static_cast<size_t>(r) * 2 * s_dim;
                for (int h = 0; h < s_heads; ++h) head_norm(key + h * s_hd, k_norm.f32(), s_hd, eps);
            }
            readout_rows = 0;
            ws.attn_out.assign(frames, 0.f);
            if (need_actor) {
                for (int r = 0; r < rows; ++r) {
                    if (!readout_row(as, masks, r)) continue;
                    if (r != readout_rows) {
                        std::memcpy(x + static_cast<size_t>(readout_rows) * D, x + static_cast<size_t>(r) * D, D * sizeof(float));
                    }
                    ++ws.attn_out[r / K];
                    ++readout_rows;
                }
                float* tail = qkv_buf + static_cast<size_t>(rows) * 2 * s_dim;
                norm_project(readout_rows, s_dim, D, x, norm_buf, qkv_w, tail, 0);
                for (int r = 0; r < readout_rows; ++r) {
                    float* query = tail + static_cast<size_t>(r) * s_dim;
                    for (int h = 0; h < s_heads; ++h) head_norm(query + h * s_hd, q_norm.f32(), s_hd, eps);
                }
            }
            spatial_attention(as, frames, decoder_frames, K_o, need_actor, ws, true, ws.attn_out.data());
            if (need_actor) project(readout_rows, D, s_dim, norm_buf, out_w, x, true);
            return;
        }
        int unique = rows;
        const bool reuse = unchanged && &qkv_w == &entry;
        const int begin = prev ? 0 : K;
        if (reuse) {
            unique = begin;
            if (begin) std::memcpy(norm_buf, x, static_cast<size_t>(begin) * D * sizeof(float));
            for (int r = begin; r < rows; ++r) {
                if (unchanged[r]) continue;
                std::memcpy(norm_buf + static_cast<size_t>(unique++) * D, x + static_cast<size_t>(r) * D, D * sizeof(float));
            }
        }
        if (unique) norm_project(unique, s_qkv_dim, D, reuse ? norm_buf : x, norm_buf, qkv_w, qkv_buf);
        for (int r = 0; r < unique; ++r) {
            float* q = qkv_buf + static_cast<size_t>(r) * s_qkv_dim;
            for (int h = 0; h < s_heads; ++h) {
                if (need_actor) head_norm(q + h * s_hd, q_norm.f32(), s_hd, eps);
                head_norm(q + s_dim + h * s_hd, k_norm.f32(), s_hd, eps);
            }
        }
        if (unique < rows) {
            for (int r = rows - 1; r >= begin && r >= unique; --r) {
                if (unchanged[r]) continue;
                std::memcpy(qkv_buf + static_cast<size_t>(r) * s_qkv_dim,
                            qkv_buf + static_cast<size_t>(--unique) * s_qkv_dim, s_qkv_dim * sizeof(float));
            }
            for (int r = begin; r < rows; ++r) {
                if (!unchanged[r]) continue;
                const auto* source = prev ? entries.data() + static_cast<size_t>(K) * D + static_cast<size_t>(r) * s_qkv_dim
                                          : qkv_buf + static_cast<size_t>(r - K) * s_qkv_dim;
                std::memcpy(qkv_buf + static_cast<size_t>(r) * s_qkv_dim, source, s_qkv_dim * sizeof(float));
            }
        }
        if (remember && &qkv_w == &entry) {
            if (!prev) {
                tags.clear();
                entries.resize(entry_size);
                tags.resize(tag_size);
            }
            auto* cache = entries.data();
            for (int i = 0; i < K; ++i) {
                if (prev && unchanged[i]) continue;
                const size_t offset = static_cast<size_t>(i) * D;
                const size_t start = static_cast<size_t>(i) * s_qkv_dim;
                std::memcpy(cache + offset, x + offset, D * sizeof(float));
                std::memcpy(cache + static_cast<size_t>(K) * D + start, qkv_buf + start, s_qkv_dim * sizeof(float));
            }
            std::memcpy(tags.data(), identity.data(), identity.size());
            std::memcpy(reinterpret_cast<uint8_t*>(tags.data()) + identity.size(), cells, cell_bytes);
        }
        spatial_attention(as, frames, decoder_frames, K_o, need_actor, ws, qkv_w.dtype == DType::Quantized);
        if (!need_actor) return;
#if !defined(__APPLE__) || !defined(__aarch64__)
        if (final && D % 16 == 0 && ffn_dim % 16 == 0 && s_dim % 16 == 0) {
            readout_rows = compact_readout(as, masks, rows, x, norm_buf);
        }
#endif
        project(final ? readout_rows : rows, D, s_dim, norm_buf, out_w, x, true);
    };

    auto decoder_query = [&](const TensorView& weight, const TensorView& gain, bool temporal) {
        const int dim = temporal ? t_hd : s_hd;
        const int width = temporal ? t_q_dim : s_dim;
        norm_project(decoder_rows, width, D_o, ws.out_rows.data(), norm_buf, weight, out_q);
        if (!temporal && !os.qk_norm) return;
        for (int r = 0; r < decoder_rows; ++r) {
            const float* cs = ws.out_head.data() + static_cast<size_t>(first_result + r / K_o) * t_hd;
            float* q = out_q + static_cast<size_t>(r) * width;
            for (int h = 0; h < width; h += dim) {
                if (os.qk_norm) head_norm(q + h, gain.f32(), dim, eps);
                if (temporal) rotate_half_split_inplace(q + h, cs, cs + half, dim);
            }
        }
    };

    for (int layer = 0; layer < L; ++layer) {
        const ActorBlockWeights& blk = model_->actor_blocks[layer];
        const OutcomeBlockWeights* dec = with_outcome ? &model_->outcome_blocks[layer] : nullptr;
        float* x = ws.rows.data();
        spatial(x, frames_total, blk.pre_spatial_qkv, blk.pre_spatial_q_norm, blk.pre_spatial_k_norm,
                blk.pre_spatial_output, 0);
        actor_ffn(x, total_rows, blk.pre_ffn_up, blk.pre_ffn_down);

        const bool last_layer = layer + 1 == L;
        const int first_query = last_layer ? first_result : 0;
        const bool history_only = idle && !dec && last_layer;
        const int kv_only_rows = D % 16 == 0 && t_q_dim % 4 == 0
            ? (history_only ? total_rows : first_query * K) : 0;
        if (kv_only_rows) {
            norm_project(kv_only_rows, 2 * t_kv_dim, D, x, norm_buf, blk.temporal_qkv, qkv_buf, t_q_dim);
        }
        if (kv_only_rows < total_rows) {
            const size_t begin = static_cast<size_t>(kv_only_rows) * D;
            norm_project(total_rows - kv_only_rows, t_qkv_dim, D, x + begin, norm_buf + begin,
                         blk.temporal_qkv, qkv_buf + static_cast<size_t>(kv_only_rows) * t_qkv_dim);
        }
        for (int bt = 0; bt < frames_total; ++bt) {
            const float* cs = ws.out_head.data() + static_cast<size_t>(bt) * t_hd;
            const int kept = bt % T - (T - live);
            const size_t batch_start = (static_cast<size_t>(layer) * B + bt / T) * streams;
            for (int k = 0; k < K; ++k) {
                const size_t row = static_cast<size_t>(bt) * K + k;
                float* q = qkv_buf + row * t_qkv_dim;
                float* key = row < static_cast<size_t>(kv_only_rows)
                    ? qkv_buf + row * (2 * t_kv_dim) : q + t_q_dim;
                if (!history_only && bt >= first_query) {
                    for (int h = 0; h < t_heads; ++h) {
                        head_norm(q + h * t_hd, blk.temporal_q_norm.f32(), t_hd, eps);
                        rotate_half_split_inplace(q + h * t_hd, cs, cs + half, t_hd);
                    }
                }
                for (int h = 0; h < t_kv; ++h) {
                    head_norm(key + h * t_hd, blk.temporal_k_norm.f32(), t_hd, eps);
                    rotate_half_split_inplace(key + h * t_hd, cs, cs + half, t_hd);
                }
                if (kept < 0) {
                    if (bf16) round_bf16(key, 2 * t_kv_dim);
                    continue;
                }
                for (int h = 0; h < t_kv; ++h) {
                    const size_t stream = batch_start + k * t_kv + h;
                    const size_t offset = stream * chunk_bytes + kept * slot_bytes;
                    float* kh = key + h * t_hd;
                    float* vh = kh + t_kv_dim;
                    if (bf16) {
                        round_bf16(kh, t_hd, staged_k + offset);
                        round_bf16(vh, t_hd, staged_v + offset);
                    } else {
                        std::memcpy(staged_k + offset, kh, slot_bytes);
                        std::memcpy(staged_v + offset, vh, slot_bytes);
                    }
                }
            }
        }
        if (history_only) break;

        if (dec) decoder_query(dec->temporal_query, dec->temporal_q_norm, true);
        temporal_attention(B, T, read_rings, layer, first_query, dec ? first_result : T, kv_only_rows, ws);
        const int frames = frames_total - first_query;
        const int rows = frames * K;
        x += static_cast<size_t>(first_query) * K * D;
        project(rows, D, t_q_dim, norm_buf, blk.temporal_output, x, true);
        actor_ffn(x, rows, blk.mid_ffn_up, blk.mid_ffn_down);

        if (dec) {
            project(decoder_rows, D_o, t_q_dim, out_q, dec->temporal_output, ws.out_rows.data(), true);
            decoder_query(dec->spatial_query, dec->spatial_q_norm, false);
        }
        spatial(x, frames, blk.post_spatial_qkv, blk.post_spatial_q_norm, blk.post_spatial_k_norm,
                blk.post_spatial_output, dec ? results : 0, last_layer);
        if (!idle || !last_layer) actor_ffn(x, last_layer ? readout_rows : rows, blk.post_ffn_up, blk.post_ffn_down);

        if (dec) {
            float* y = ws.out_rows.data();
            float* h = qkv_buf;
            project(decoder_rows, D_o, s_dim, out_q, dec->spatial_output, y, true);
            if (os.ffn_kind == "swiglu") {
                rms_norm_rows(y, norm_buf, decoder_rows, D_o, eps);
                project(decoder_rows, 2 * F_o, D_o, norm_buf, dec->ffn_gate_value, h, false,
                        dec->ffn_gate_value_bias.f32());
                for (int r = 0; r < decoder_rows; ++r) {
                    const float* row = h + static_cast<size_t>(r) * (2 * F_o);
                    float* dst = h + static_cast<size_t>(r) * F_o;
                    for (int j = 0; j < F_o; ++j) {
                        const float g = row[j];
                        dst[j] = (g / (1.0f + std::exp(-g))) * row[j + F_o];
                    }
                }
                project(decoder_rows, D_o, F_o, h, dec->ffn_output, y, true, dec->ffn_output_bias.f32());
            } else {
                relu2_ffn(decoder_rows, D_o, F_o, y, norm_buf, h, dec->ffn_up, dec->ffn_down);
            }
        }
    }

    out.batch = B;
    out.frames = last_only ? 1 : T;
    out.actions = as.actions;
    out.has_outcome = false;
    if (!idle) {
        actor_readout(*model_, ws.rows.data() + row_offset * D, readout_rows, masks, ws, out);
    }
    if (with_outcome) {
        outcome_readout(*model_, masks, ws, out);
    }

    for (int b = 0; b < B; ++b) {
        RingHistory* ring = write_rings ? write_rings[b] : nullptr;
        if (!ring) continue;
        if (live) {
            const int start = static_cast<int>((ring->position() + T - live) % ring_cap);
            const int first = std::min(live, ring_cap - start);
            for (int layer = 0; layer < L; ++layer) {
                const size_t base = (static_cast<size_t>(layer) * B + b) * streams;
                for (int stream = 0; stream < streams; ++stream) {
                    const size_t off = (base + stream) * chunk_bytes;
                    ring->write_kv(layer, stream, start, first, staged_k + off, staged_v + off);
                    if (first < live) {
                        const size_t wrap = off + first * slot_bytes;
                        ring->write_kv(layer, stream, 0, live - first, staged_k + wrap, staged_v + wrap);
                    }
                }
            }
        }
        ring->advance_counters(T);
    }
}

}  // namespace mikiri
