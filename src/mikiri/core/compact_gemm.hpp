#pragma once

#include "mikiri/core/compact_arm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

#if defined(__x86_64__) && defined(__AVX2__) && !defined(_MSC_VER) && \
    ((!defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 14))
#include <cpuid.h>
#define MIKIRI_VNNI256
#endif

namespace mikiri {
namespace {
namespace compact {

template<class W, bool Unit, bool Rms>
inline float quantize(const float* x, const float* gain, int n, int16_t* dst, float limit, float eps) {
    float ss = 0.0f;
    float xx = 0.0f;
    float mx = 0.0f;
#if defined(__AVX512F__)
    __m512 u = _mm512_setzero_ps(), v = _mm512_setzero_ps();
    __m512i peak = _mm512_setzero_si512();
    for (int k = 0; k < n; k += 16) {
        const __m512 a = _mm512_loadu_ps(x + k);
        const __m512 y = Unit ? a : _mm512_mul_ps(a, _mm512_loadu_ps(gain + k));
        if constexpr (Rms) u = _mm512_add_ps(u, _mm512_mul_ps(a, a));
        if constexpr (sizeof(W) == 2) v = _mm512_add_ps(v, _mm512_mul_ps(y, y));
        const auto bits = _mm512_and_si512(_mm512_set1_epi32(0x7fffffff), _mm512_castps_si512(y));
        peak = _mm512_max_epi32(peak, bits);
    }
    auto reduce = [](__m512 a) {
        const auto hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
        const auto t = _mm256_add_ps(hi, _mm512_castps512_ps256(a));
        auto p = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
        p = _mm_add_ps(p, _mm_movehl_ps(p, p));
        return _mm_cvtss_f32(_mm_add_ss(p, _mm_shuffle_ps(p, p, 0x55)));
    };
    if constexpr (Rms) xx = reduce(u);
    if constexpr (sizeof(W) == 2) ss = reduce(v);
    mx = _mm_cvtss_f32(_mm_castsi128_ps(_mm_cvtsi32_si128(_mm512_reduce_max_epi32(peak))));
#elif defined(__AVX2__)
    __m256 s[2] = {}, q[2] = {};
    __m256i m[2] = {};
    for (int k = 0; k < n; k += 16) {
        for (int j = 0; j < 2; ++j) {
            const int off = k + 8*j;
            const __m256 v = _mm256_loadu_ps(x + off);
            const __m256 y = Unit ? v : _mm256_mul_ps(v, _mm256_loadu_ps(gain + off));
            if constexpr (Rms) q[j] = _mm256_add_ps(q[j], _mm256_mul_ps(v, v));
            if constexpr (sizeof(W) == 2) s[j] = _mm256_add_ps(s[j], _mm256_mul_ps(y, y));
            const auto bits = _mm256_castps_si256(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), y));
            m[j] = _mm256_max_epi32(m[j], bits);
        }
    }
    auto reduce = [](__m256 a) {
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        return _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 0x55)));
    };
    if constexpr (Rms) xx = reduce(_mm256_add_ps(q[0], q[1]));
    if constexpr (sizeof(W) == 2) ss = reduce(_mm256_add_ps(s[0], s[1]));
    const auto peak = _mm256_max_epi32(m[0], m[1]);
    __m128i lo = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    lo = _mm_max_epi32(lo, _mm_srli_si128(lo, 8));
    mx = _mm_cvtss_f32(_mm_castsi128_ps(_mm_max_epi32(lo, _mm_srli_si128(lo, 4))));
#elif defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t rms[2] = {}, sum[2] = {};
    uint32x4_t peak[2] = {};
    for (int k = 0; k < n; k += 8) {
        for (int j = 0; j < 2; ++j) {
            const int off = k + j*4;
            const auto a = vld1q_f32(x + off);
            const auto y = Unit ? a : vmulq_f32(a, vld1q_f32(gain + off));
            if constexpr (Rms) rms[j] = vfmaq_f32(rms[j], a, a);
            if constexpr (sizeof(W) == 2) sum[j] = vfmaq_f32(sum[j], y, y);
            peak[j] = vmaxq_u32(peak[j], vreinterpretq_u32_f32(vabsq_f32(y)));
        }
    }
    if constexpr (Rms) xx = vaddvq_f32(vaddq_f32(rms[0], rms[1]));
    if constexpr (sizeof(W) == 2) ss = vaddvq_f32(vaddq_f32(sum[0], sum[1]));
    const uint32_t val = vmaxvq_u32(vmaxq_u32(peak[0], peak[1]));
    std::memcpy(&mx, &val, 4);
#elif defined(__wasm_simd128__)
    auto peak = wasm_i32x4_splat(0);
    auto add_squares = [](float sum, v128_t v) {
        const auto square = wasm_f32x4_mul(v, v);
        sum += wasm_f32x4_extract_lane(square, 0);
        sum += wasm_f32x4_extract_lane(square, 1);
        sum += wasm_f32x4_extract_lane(square, 2);
        return sum + wasm_f32x4_extract_lane(square, 3);
    };
    for (int k = 0; k < n; k += 4) {
        const auto a = wasm_v128_load(x + k);
        const auto y = Unit ? a : wasm_f32x4_mul(a, wasm_v128_load(gain + k));
        if constexpr (Rms) xx = add_squares(xx, a);
        if constexpr (sizeof(W) == 2) ss = add_squares(ss, y);
        peak = wasm_i32x4_max(peak, wasm_f32x4_abs(y));
    }
    peak = wasm_i32x4_max(peak, wasm_i32x4_shuffle(peak, peak, 2, 3, 0, 1));
    peak = wasm_i32x4_max(peak, wasm_i32x4_shuffle(peak, peak, 1, 0, 3, 2));
    mx = wasm_f32x4_extract_lane(peak, 0);
#else
    for (int i = 0; i < n; ++i) {
        const float v = Unit ? x[i] : x[i] * gain[i];
        if constexpr (Rms) xx += x[i] * x[i];
        if constexpr (sizeof(W) == 2) ss += v * v;
        if (!std::isfinite(v)) {
            mx = std::numeric_limits<float>::infinity();
            break;
        }
        mx = std::max(mx, std::abs(v));
    }
#endif
    if (!std::isfinite(mx) || !std::isfinite(ss)) {
        std::fill_n(dst, n, int16_t{0});
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float scale = sizeof(W) == 1 ? std::max(mx / limit, 1.e-20f) :
                        std::max({std::sqrt(ss) / limit, mx / 32760.0f, 1.e-20f});
    const float mul = 1.0f / scale;
#if defined(__AVX512F__)
    for (int k = 0; k < n; k += 16) {
        auto a = _mm512_loadu_ps(x + k);
        if constexpr (!Unit) a = _mm512_mul_ps(a, _mm512_loadu_ps(gain + k));
        const auto z = _mm512_cvtps_epi32(_mm512_mul_ps(a, _mm512_set1_ps(mul)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), _mm512_cvtsepi32_epi16(z));
    }
#elif defined(__AVX2__)
    for (int k = 0; k < n; k += 16) {
        auto load = [&](int j) {
            __m256 v = _mm256_loadu_ps(x + j);
            if constexpr (!Unit) v = _mm256_mul_ps(v, _mm256_loadu_ps(gain + j));
            return _mm256_cvtps_epi32(_mm256_mul_ps(v, _mm256_set1_ps(mul)));
        };
        __m256i packed = _mm256_packs_epi32(load(k), load(k + 8));
        _mm256_store_si256(reinterpret_cast<__m256i*>(dst + k), _mm256_permute4x64_epi64(packed, 0xd8));
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    for (int k = 0; k < n; k += 8) {
        auto load = [&](int j) {
            auto v = vld1q_f32(x + j);
            if constexpr (!Unit) v = vmulq_f32(v, vld1q_f32(gain + j));
            return vcvtnq_s32_f32(vmulq_n_f32(v, mul));
        };
        vst1q_s16(dst + k, vqmovn_high_s32(vqmovn_s32(load(k)), load(k + 4)));
    }
#elif defined(__wasm_simd128__)
    for (int k = 0; k < n; k += 8) {
        auto load = [&](int j) {
            auto v = wasm_v128_load(x + j);
            if constexpr (!Unit) v = wasm_f32x4_mul(v, wasm_v128_load(gain + j));
            v = wasm_f32x4_mul(v, wasm_f32x4_splat(mul));
            return wasm_i32x4_trunc_sat_f32x4(wasm_f32x4_nearest(v));
        };
        wasm_v128_store(dst + k, wasm_i16x8_narrow_i32x4(load(k), load(k + 4)));
    }
#else
    for (int k = 0; k < n; ++k) {
        const float v = (Unit ? x[k] : x[k] * gain[k]) * mul;
        dst[k] = static_cast<int16_t>(std::nearbyint(std::max(-32760.f, std::min(v, 32760.f))));
    }
#endif
    return Rms ? scale / std::sqrt(xx / static_cast<float>(n) + eps) : scale;
}

inline int pair(const int16_t* src) {
    int v;
    std::memcpy(&v, src, 4);
    return v;
}

#if defined(__AVX2__)
template<class W>
inline __m256i load(const W* p) {
    if constexpr (sizeof(W) == 1) return _mm256_cvtepi8_epi16(_mm_load_si128(reinterpret_cast<const __m128i*>(p)));
    return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));
}

inline __m256 finish256(__m256i acc, __m256 factor, const float* y, bool add) {
    const auto v = _mm256_cvtepi32_ps(acc);
    if (!add) return _mm256_mul_ps(v, factor);
#if defined(__FMA__) || defined(_MSC_VER)
    return _mm256_fmadd_ps(v, factor, _mm256_loadu_ps(y));
#else
    return _mm256_add_ps(_mm256_mul_ps(v, factor), _mm256_loadu_ps(y));
#endif
}
#endif

#if defined(__AVX2__) || defined(__wasm_simd128__)
struct Record {
    int offset;
    int value;
};

inline Record get_record(const float* entries, int i) {
    Record r;
    std::memcpy(&r, entries + 2*i, sizeof(r));
    return r;
}

inline bool nonzero(int m, int k, int block, const int16_t* x, int threshold,
                    float* entries, int capacity, int* offsets) {
    static_assert(sizeof(Record) == 2 * sizeof(float));
    int count = 0;
    for (int i = 0; i < m; ++i) {
        offsets[i] = count;
        if (count + k/2 > capacity) return false;
        const int16_t* src = x + i*k;
#if defined(__AVX512F__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        const int step = 2 * block;
        auto lanes = _mm512_set_epi64(7*step, 6*step, 5*step, 4*step, 3*step, 2*step, step, 0);
        for (int d = 0; d < k; d += 16) {
            const auto pairs = _mm256_load_si256(reinterpret_cast<const __m256i*>(src + d));
            const auto values = _mm512_slli_epi64(_mm512_cvtepu32_epi64(pairs), 32);
            const auto mask = _mm512_test_epi64_mask(values, values);
            const auto records = _mm512_maskz_compress_epi64(mask, _mm512_or_epi64(lanes, values));
            _mm512_storeu_si512(entries + count*2, records);
            count += __builtin_popcount(mask);
            lanes = _mm512_add_epi64(lanes, _mm512_set1_epi64(8*step));
        }
#else
        for (int d = 0; d < k; d += 2) {
            const Record r{d*block, pair(src + d)};
            std::memcpy(entries + 2*count, &r, sizeof(r));
            count += r.value != 0;
        }
#endif
        if (i >= 3 && count * 100 > (i+1) * (k/2) * threshold) return false;
    }
    offsets[m] = count;
    return true;
}
#endif

#if defined(__AVX2__)
template<bool Vnni>
inline __m256i dot256(__m256i sum, __m256i a, __m256i b) {
#if defined(MIKIRI_VNNI256)
    if constexpr (Vnni) {
        __asm__("%{vex%} vpdpwssd %1, %2, %0" : "+x"(sum) : "x"(a), "x"(b));
        return sum;
    }
#endif
    return _mm256_add_epi32(sum, _mm256_madd_epi16(a, b));
}

template<bool Vnni, class W>
bool sparse(int m, int n, int k, const int16_t* x, const W* w,
            const float* scale, const float* gain, float* y, float* entries) {
    int offsets[41];
    constexpr int width = Vnni ? 64 : 32;
    if (n % width || m < 6 || !nonzero(m, k, 16, x, Vnni ? 52 : 46, entries, m*n/2, offsets)) return false;
    for (int c = 0; c < n; c += width) {
        const W* column = w + c*k;
        for (int i = 0; i < m; ++i) {
            __m256i sum[width/8] = {};
            for (int p = offsets[i]; p < offsets[i+1]; ++p) {
                const Record e = get_record(entries, p);
                const auto a = _mm256_set1_epi32(e.value);
                for (int j = 0; j < width/16; ++j) {
                    const W* b = column + e.offset + j*16*k;
                    sum[2*j] = dot256<Vnni>(sum[2*j], a, load(b));
                    sum[2*j+1] = dot256<Vnni>(sum[2*j+1], a, load(b + 16));
                }
            }
            for (int j = 0; j < width/8; ++j) {
                float* dst = y + i*n + c + j*8;
                const auto f = _mm256_mul_ps(_mm256_set1_ps(scale[i]), _mm256_loadu_ps(gain + c + j*8));
                _mm256_storeu_ps(dst, finish256(sum[j], f, dst, true));
            }
        }
    }
    return true;
}

#if defined(MIKIRI_VNNI256)
inline bool has_vnni256() {
    static const bool available = [] {
        unsigned a, b, c, d;
        return __get_cpuid_count(7, 0, &a, &b, &c, &d) && a >= 1 &&
               __get_cpuid_count(7, 1, &a, &b, &c, &d) && (a & (1u << 4));
    }();
    return available;
}
#endif

template<int R, bool Vnni, class W>
inline void avx2_tile(int k, int block, int n, const int16_t* x, const W* w,
                      const float* scale, const float* gain, float* y, bool add) {
    __m256i acc[R][2] = {};
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    if constexpr (R == 6) {
        const int16_t* a = x;
        const W* b = w;
        const intptr_t d = k * sizeof(*x);
        const int16_t* end = x + k;
#if defined(MIKIRI_VNNI256)
#define MIKIRI_ACCUM(weight, lane) \
            ".if %c[dot]\n\t" \
            "%{vex%} vpdpwssd %%ymm14, %%ymm" #weight ", %[c" #lane "]\n\t" \
            ".else\n\t" \
            "vpmaddwd %%ymm14, %%ymm" #weight ", %%ymm15\n\t" \
            "vpaddd %%ymm15, %[c" #lane "], %[c" #lane "]\n\t" \
            ".endif\n\t"
#else
#define MIKIRI_ACCUM(weight, lane) \
            "vpmaddwd %%ymm14, %%ymm" #weight ", %%ymm15\n\t" \
            "vpaddd %%ymm15, %[c" #lane "], %[c" #lane "]\n\t"
#endif
        __asm__ volatile (
            "vpxor %[c0], %[c0], %[c0]\n\t"
            "vpxor %[c1], %[c1], %[c1]\n\t"
            "vpxor %[c2], %[c2], %[c2]\n\t"
            "vpxor %[c3], %[c3], %[c3]\n\t"
            "vpxor %[c4], %[c4], %[c4]\n\t"
            "vpxor %[c5], %[c5], %[c5]\n\t"
            "vpxor %[c6], %[c6], %[c6]\n\t"
            "vpxor %[c7], %[c7], %[c7]\n\t"
            "vpxor %[c8], %[c8], %[c8]\n\t"
            "vpxor %[c9], %[c9], %[c9]\n\t"
            "vpxor %[c10], %[c10], %[c10]\n\t"
            "vpxor %[c11], %[c11], %[c11]\n\t"
            ".p2align 6\n\t"
            "1:\n\t"
            ".rept %c[unroll]\n\t"
            ".if %c[bytes] == 1\n\t"
            "vpmovsxbw (%[b]), %%ymm12\n\t"
            "vpmovsxbw 16(%[b]), %%ymm13\n\t"
            ".else\n\t"
            "vmovdqa (%[b]), %%ymm12\n\t"
            "vmovdqa 32(%[b]), %%ymm13\n\t"
            ".endif\n\t"
            "vpbroadcastd 0(%[a]), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 0)
            MIKIRI_ACCUM(13, 1)
            "vpbroadcastd 0(%[a],%[d]), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 2)
            MIKIRI_ACCUM(13, 3)
            "vpbroadcastd 0(%[a],%[d],2), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 4)
            MIKIRI_ACCUM(13, 5)
            "vpbroadcastd 0(%[a],%[d3]), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 6)
            MIKIRI_ACCUM(13, 7)
            "vpbroadcastd 0(%[a],%[d],4), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 8)
            MIKIRI_ACCUM(13, 9)
            "vpbroadcastd 0(%[a],%[d5]), %%ymm14\n\t"
            MIKIRI_ACCUM(12, 10)
            MIKIRI_ACCUM(13, 11)
            "add $4, %[a]\n\t"
            "add $%c[step], %[b]\n\t"
            ".endr\n\t"
            "cmp %[end], %[a]\n\t"
            "jne 1b\n\t"
            : [c0] "=&x"(acc[0][0]),
              [c1] "=&x"(acc[0][1]),
              [c2] "=&x"(acc[1][0]),
              [c3] "=&x"(acc[1][1]),
              [c4] "=&x"(acc[2][0]),
              [c5] "=&x"(acc[2][1]),
              [c6] "=&x"(acc[3][0]),
              [c7] "=&x"(acc[3][1]),
              [c8] "=&x"(acc[4][0]),
              [c9] "=&x"(acc[4][1]),
              [c10] "=&x"(acc[5][0]),
              [c11] "=&x"(acc[5][1]),
              [a] "+&r"(a), [b] "+&r"(b)
            : [unroll] "i"(Vnni ? 2 : 4), [dot] "i"(Vnni ? 1 : 0),
              [bytes] "i"(sizeof(W)), [step] "i"(32 * sizeof(W)),
              [d] "r"(d), [end] "r"(end), [d3] "r"(3 * d), [d5] "r"(5 * d)
            : "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
#undef MIKIRI_ACCUM
    } else
#endif
    for (int i = 0; i < k; i += 2) {
        const W* cur = w + i * block;
        const __m256i a = load(cur);
        const __m256i b = load(cur + 16);
        for (int j = 0; j < R; ++j) {
            const __m256i v = _mm256_set1_epi32(pair(x + j * k + i));
            acc[j][0] = dot256<Vnni>(acc[j][0], a, v);
            acc[j][1] = dot256<Vnni>(acc[j][1], b, v);
        }
    }
    for (int j = 0; j < R; ++j) {
        for (int c = 0; c < 2; ++c) {
            float* dst = y + j * n + c * 8;
            const auto factor = _mm256_mul_ps(_mm256_set1_ps(scale[j]), _mm256_loadu_ps(gain + c * 8));
            _mm256_storeu_ps(dst, finish256(acc[j][c], factor, dst, add));
        }
    }
}

#if defined(MIKIRI_VNNI256)
template<class W>
inline void dot3x32(int k, int n, const int16_t* x, const W* w, const float* scale,
                    const float* gain, float* y, bool add) {
    __m256i acc[3][4];
    const W* right = w + 16*k;
    const auto* end = x + k;
    const intptr_t step = k * sizeof(*x);
#define MIKIRI_ZERO_ROW(r) \
        "vpxor %[c" #r "0], %[c" #r "0], %[c" #r "0]\n\t" \
        "vpxor %[c" #r "1], %[c" #r "1], %[c" #r "1]\n\t" \
        "vpxor %[c" #r "2], %[c" #r "2], %[c" #r "2]\n\t" \
        "vpxor %[c" #r "3], %[c" #r "3], %[c" #r "3]\n\t"
#define MIKIRI_DOT_COL(c, base, small, large) \
        ".if %c[bytes] == 1\n\t" \
        "vpmovsxbw " #small "(%[" #base "]), %%ymm15\n\t" \
        ".else\n\t" \
        "vmovdqa " #large "(%[" #base "]), %%ymm15\n\t" \
        ".endif\n\t" \
        "%{vex%} vpdpwssd %%ymm12, %%ymm15, %[c0" #c "]\n\t" \
        "%{vex%} vpdpwssd %%ymm13, %%ymm15, %[c1" #c "]\n\t" \
        "%{vex%} vpdpwssd %%ymm14, %%ymm15, %[c2" #c "]\n\t"
#define MIKIRI_SUM_ROW(r) \
        [c##r##0] "=&x"(acc[r][0]), [c##r##1] "=&x"(acc[r][1]), \
        [c##r##2] "=&x"(acc[r][2]), [c##r##3] "=&x"(acc[r][3])
    __asm__ volatile (
        MIKIRI_ZERO_ROW(0)
        MIKIRI_ZERO_ROW(1)
        MIKIRI_ZERO_ROW(2)
        ".p2align 5\n\t"
        "1:\n\t"
        "vpbroadcastd (%[x]), %%ymm12\n\t"
        "vpbroadcastd (%[x],%[d]), %%ymm13\n\t"
        "vpbroadcastd (%[x],%[d],2), %%ymm14\n\t"
        MIKIRI_DOT_COL(0, w, 0, 0)
        MIKIRI_DOT_COL(1, w, 16, 32)
        MIKIRI_DOT_COL(2, right, 0, 0)
        MIKIRI_DOT_COL(3, right, 16, 32)
        "add $4, %[x]\n\t"
        "add $%c[inc], %[w]\n\t"
        "add $%c[inc], %[right]\n\t"
        "cmp %[end], %[x]\n\t"
        "jne 1b"
        : MIKIRI_SUM_ROW(0), MIKIRI_SUM_ROW(1), MIKIRI_SUM_ROW(2),
          [x] "+&r"(x), [w] "+&r"(w), [right] "+&r"(right)
        : [d] "r"(step), [end] "r"(end), [bytes] "i"(sizeof(W)), [inc] "i"(32 * sizeof(W))
        : "ymm12", "ymm13", "ymm14", "ymm15", "cc", "memory");
#undef MIKIRI_SUM_ROW
#undef MIKIRI_DOT_COL
#undef MIKIRI_ZERO_ROW
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 4; ++j) {
            float* dst = y + i*n + j*8;
            const auto f = _mm256_mul_ps(_mm256_set1_ps(scale[i]), _mm256_loadu_ps(gain + j*8));
            _mm256_storeu_ps(dst, finish256(acc[i][j], f, dst, add));
        }
    }
}
#endif

template<bool Vnni, class W>
inline void avx2(int m, int n, int k, int block, int offset, const int16_t* x, const W* w,
                 const float* scale, const float* gain, float* y, bool add) {
#if defined(MIKIRI_VNNI256)
    if (Vnni && block == 16 && n % 32 == 0 && m >= 3 && m % 6) {
        const int rows = m / 3 * 3;
        for (int j = 0; j < n; j += 32) {
            for (int i = 0; i < rows; i += 3) {
                if (j + 32 < n) {
                    const W* next = w + (j+32)*k;
                    const int span = (32*k + 12) / 13;
                    for (int p = i/3*span; p < std::min((i/3+1)*span, 32*k); p += 128/sizeof(W)) {
                        _mm_prefetch(reinterpret_cast<const char*>(next + p), _MM_HINT_T1);
                    }
                }
                dot3x32(k, n, x + i*k, w + j*k, scale + i, gain + j, y + i*n + j, add);
            }
        }
        x += rows*k;
        scale += rows;
        y += rows*n;
        m -= rows;
        if (!m) return;
    }
#endif
    for (int j = 0; j < n; j += 16) {
        const int c = j + offset;
        const W* column = w + (c - c % block) * k + 2 * (c % block);
        int i = 0;
        for (; block == 16 && i + 6 <= m; i += 6) {
            avx2_tile<6, Vnni>(k, block, n, x + i * k, column, scale + i, gain + j, y + i * n + j, add);
        }
        for (; i + 3 <= m; i += 3) {
            avx2_tile<3, Vnni>(k, block, n, x + i * k, column, scale + i, gain + j, y + i * n + j, add);
        }
        for (; i + 2 <= m; i += 2) {
            avx2_tile<2, Vnni>(k, block, n, x + i * k, column, scale + i, gain + j, y + i * n + j, add);
        }
        if (i < m) avx2_tile<1, Vnni>(k, block, n, x + i * k, column, scale + i, gain + j, y + i * n + j, add);
    }
}

#if defined(__AVX512F__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
template<class W>
__attribute__((target("avx512vnni,avx512bw"),always_inline))
inline void sparse_step(__m512i (&sum)[4], const W* column, Record e) {
    const auto v = _mm512_set1_epi32(e.value);
    const W* b = column + e.offset;
    #pragma GCC unroll 4
    for (int c = 0; c < 4; ++c) {
        __m512i z;
        if constexpr (sizeof(W) == 1) {
            z = _mm512_cvtepi8_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(b + c*32)));
        } else z = _mm512_load_si512(b + c*32);
        sum[c] = _mm512_dpwssd_epi32(sum[c], z, v);
    }
}

template<class W>
__attribute__((target("avx512vnni,avx512bw")))
bool sparse512(int m, int n, int k, const int16_t* x, const W* w,
               const float* scale, const float* gain, float* y, float* entries) {
    int offsets[41];
    if (m < 4 || !nonzero(m, k, 64, x, 52, entries, m*n/2, offsets)) return false;
    for (int j = 0; j < n; j += 64) {
        const W* col = w + j*k;
        for (int i = 0; i < m; ++i) {
            __m512i sum[4] = {}, odd[4] = {};
            int p = offsets[i];
            #pragma GCC unroll 2
            for (; p + 1 < offsets[i+1]; p += 2) {
                sparse_step(sum, col, get_record(entries, p));
                sparse_step(odd, col, get_record(entries, p+1));
            }
            if (p < offsets[i+1]) sparse_step(sum, col, get_record(entries, p));
            #pragma GCC unroll 4
            for (int c = 0; c < 4; ++c) {
                float* dst = y + i*n + j + c*16;
                const auto f = _mm512_mul_ps(_mm512_set1_ps(scale[i]), _mm512_loadu_ps(gain + j+c*16));
                const auto a = _mm512_cvtepi32_ps(_mm512_add_epi32(sum[c], odd[c]));
                _mm512_storeu_ps(dst, _mm512_fmadd_ps(a, f, _mm512_loadu_ps(dst)));
            }
        }
    }
    return true;
}

template<class W>
__attribute__((target("avx512vnni,avx512bw"),always_inline))
inline void dot5x64(__m512i (&sums)[5][4], const int16_t* a, const W* b, int k) {
    const int16_t* end = a + k;
    const intptr_t step = k * sizeof(*a);
#define MIKIRI_ZERO_ROW(r) \
        "vpxord %[c" #r "0], %[c" #r "0], %[c" #r "0]\n\t" \
        "vpxord %[c" #r "1], %[c" #r "1], %[c" #r "1]\n\t" \
        "vpxord %[c" #r "2], %[c" #r "2], %[c" #r "2]\n\t" \
        "vpxord %[c" #r "3], %[c" #r "3], %[c" #r "3]\n\t"
#define MIKIRI_DOT_COL(c, small, large) \
        ".if %c[bytes] == 1\n\t" \
        "vpmovsxbw " #small "(%[b]), %%zmm29\n\t" \
        ".else\n\t" \
        "vmovdqa64 " #large "(%[b]), %%zmm29\n\t" \
        ".endif\n\t" \
        "vpdpwssd %%zmm24, %%zmm29, %[c0" #c "]\n\t" \
        "vpdpwssd %%zmm25, %%zmm29, %[c1" #c "]\n\t" \
        "vpdpwssd %%zmm26, %%zmm29, %[c2" #c "]\n\t" \
        "vpdpwssd %%zmm27, %%zmm29, %[c3" #c "]\n\t" \
        "vpdpwssd %%zmm28, %%zmm29, %[c4" #c "]\n\t"
#define MIKIRI_SUM_ROW(r) \
        [c##r##0] "=&v"(sums[r][0]), [c##r##1] "=&v"(sums[r][1]), \
        [c##r##2] "=&v"(sums[r][2]), [c##r##3] "=&v"(sums[r][3])
    __asm__ volatile (
        MIKIRI_ZERO_ROW(0)
        MIKIRI_ZERO_ROW(1)
        MIKIRI_ZERO_ROW(2)
        MIKIRI_ZERO_ROW(3)
        MIKIRI_ZERO_ROW(4)
        ".p2align 5\n\t"
        "1:\n\t"
        ".rept 2\n\t"
        "vpbroadcastd (%[a]), %%zmm24\n\t"
        "vpbroadcastd (%[a],%[d]), %%zmm25\n\t"
        "vpbroadcastd (%[a],%[d],2), %%zmm26\n\t"
        "vpbroadcastd (%[a],%[d3]), %%zmm27\n\t"
        "vpbroadcastd (%[a],%[d],4), %%zmm28\n\t"
        MIKIRI_DOT_COL(0, 0, 0)
        MIKIRI_DOT_COL(1, 32, 64)
        MIKIRI_DOT_COL(2, 64, 128)
        MIKIRI_DOT_COL(3, 96, 192)
        "add $4, %[a]\n\t"
        "add $%c[inc], %[b]\n\t"
        ".endr\n\t"
        "cmp %[end], %[a]\n\t"
        "jne 1b"
        : MIKIRI_SUM_ROW(0), MIKIRI_SUM_ROW(1), MIKIRI_SUM_ROW(2), MIKIRI_SUM_ROW(3), MIKIRI_SUM_ROW(4),
          [a] "+&r"(a), [b] "+&r"(b)
        : [bytes] "i"(sizeof(W)), [inc] "i"(128 * sizeof(W)), [d] "r"(step), [end] "r"(end), [d3] "r"(3 * step)
        : "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "cc", "memory");
#undef MIKIRI_SUM_ROW
#undef MIKIRI_DOT_COL
#undef MIKIRI_ZERO_ROW
}

template<int C, class W>
__attribute__((target("avx512vnni,avx512bw")))
void vnni(int m, int n, int k, const int16_t* x, const W* w,
          const float* scale, const float* gain, float* y, bool add) {
    constexpr int R = 5;
    for (int j = 0; j < n; j += 16 * C) {
        for (int i = 0; i < m; i += R) {
            __m512i sums[R][C] = {};
            const int16_t* a = x + i * k;
            const W* b = w + j * k;
            if constexpr (C == 4) {
                dot5x64(sums, a, b, k);
            } else for (int t = 0; t < k; t += 2) {
                __m512i weight[C];
                for (int c = 0; c < C; ++c) {
                    if constexpr (sizeof(W) == 1) {
                        const auto packed = _mm256_load_si256(reinterpret_cast<const __m256i*>(b + c*32));
                        weight[c] = _mm512_cvtepi8_epi16(packed);
                    } else {
                        weight[c] = _mm512_load_si512(b + c*32);
                    }
                }
                b += C*32;
                for (int r = 0; r < R; ++r) {
                    const auto v = _mm512_set1_epi32(pair(a + r * k + t));
                    for (int c = 0; c < C; ++c) sums[r][c] = _mm512_dpwssd_epi32(sums[r][c], weight[c], v);
                }
            }
            #pragma GCC unroll 5
            for (int r = 0; r < R; ++r) {
                if (i + r >= m) continue;
                #pragma GCC unroll 4
                for (int c = 0; c < C; ++c) {
                    float* dst = y + (i + r) * n + j + c * 16;
                    const auto f = _mm512_mul_ps(_mm512_set1_ps(scale[i+r]), _mm512_loadu_ps(gain + j + c * 16));
                    const auto v = _mm512_cvtepi32_ps(sums[r][c]);
                    const auto result = add ? _mm512_fmadd_ps(f, v, _mm512_loadu_ps(dst)) : _mm512_mul_ps(f, v);
                    _mm512_storeu_ps(dst, result);
                }
            }
        }
    }
}
#endif
#endif

#if !defined(__AVX2__) && (defined(__wasm_simd128__) || defined(__SSE2__) || defined(_M_X64) || \
                           (defined(__aarch64__) && defined(__ARM_NEON)))
#define MIKIRI_COMPACT_128
#if defined(__wasm_simd128__)
using IVec = v128_t;
inline IVec weight8(const int8_t* p) { return wasm_i16x8_load8x8(p); }
inline IVec weight8(const int16_t* p) { return wasm_v128_load(p); }
inline IVec splat(int v) { return wasm_i32x4_splat(v); }
inline IVec dot(IVec a, IVec b, IVec sum) { return wasm_i32x4_add(sum, wasm_i32x4_dot_i16x8(a, b)); }
inline void finish(float* y, IVec v, const float* scale, float factor, bool add) {
    const auto f = wasm_f32x4_mul(wasm_f32x4_splat(factor), wasm_v128_load(scale));
    auto out = wasm_f32x4_mul(wasm_f32x4_convert_i32x4(v), f);
    if (add) out = wasm_f32x4_add(wasm_v128_load(y), out);
    wasm_v128_store(y, out);
}

template<class W>
bool sparse128(int m, int n, int k, const int16_t* x, const W* w,
               const float* scale, const float* gain, float* y, float* entries) {
    int offsets[41];
    if (m < 3 || !nonzero(m, k, 16, x, 50, entries, m*n/2, offsets)) return false;
    for (int j = 0; j < n; j += 16) {
        const W* column = w + j*k;
        for (int i = 0; i < m; ++i) {
            IVec sum[4] = {};
            for (int p = offsets[i]; p < offsets[i+1]; ++p) {
                const Record e = get_record(entries, p);
                const auto v = splat(e.value);
                for (int c = 0; c < 4; ++c) {
                    sum[c] = dot(v, weight8(column + e.offset + c*8), sum[c]);
                }
            }
            for (int c = 0; c < 4; ++c) {
                finish(y + i*n + j + c*4, sum[c], gain + j + c*4, scale[i], true);
            }
        }
    }
    return true;
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
using IVec = int32x4_t;
inline int16x8x2_t weight_pairs(const int8_t* p) {
    const auto w = vld2_s8(p);
    return {vmovl_s8(w.val[0]), vmovl_s8(w.val[1])};
}

inline int16x8x2_t weight_pairs(const int16_t* p) {
    return vld2q_s16(p);
}

template<int Lane, class W>
inline void accumulate_neon(int32x4_t (&sums)[4][4], const int16x4_t (&a)[4], const W* b) {
    for (int c = 0; c < 2; ++c) {
        const auto pair = weight_pairs(b + c * 16);
        const int16x8_t lo = pair.val[0], hi = pair.val[1];
        for (int r = 0; r < 4; ++r) {
            auto& x = sums[r][2*c];
            auto& y = sums[r][2*c+1];
            x = vmlal_lane_s16(x, vget_low_s16(lo), a[r], Lane);
            y = vmlal_high_lane_s16(y, lo, a[r], Lane);
            x = vmlal_lane_s16(x, vget_low_s16(hi), a[r], Lane + 1);
            y = vmlal_high_lane_s16(y, hi, a[r], Lane + 1);
        }
    }
}

inline void finish(float* y, IVec v, const float* scale, float factor, bool add) {
    detail::arm_store(y, v, scale, factor, add);
}
#else
using IVec = __m128i;
inline IVec weight8(const int8_t* p) {
    const auto a = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm_unpacklo_epi8(a, _mm_cmpgt_epi8(_mm_setzero_si128(), a));
}
inline IVec weight8(const int16_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline IVec splat(int v) { return _mm_set1_epi32(v); }
inline IVec dot(IVec a, IVec b, IVec sum) { return _mm_add_epi32(sum, _mm_madd_epi16(a, b)); }
inline void finish(float* y, IVec v, const float* scale, float factor, bool add) {
    const auto f = _mm_mul_ps(_mm_loadu_ps(scale), _mm_set1_ps(factor));
    auto out = _mm_mul_ps(_mm_cvtepi32_ps(v), f);
    if (add) out = _mm_add_ps(_mm_loadu_ps(y), out);
    _mm_storeu_ps(y, out);
}
#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
constexpr int tile_rows = 4;
#else
constexpr int tile_rows = 2;
#endif

template<class W>
void gemm128(int m, int n, int k, const int16_t* x, const W* w,
             const float* scale, const float* gain, float* y, bool add) {
    constexpr int rows = tile_rows;
    for (int j = 0; j < n; j += 16) {
        for (int i = 0; i < m; i += rows) {
            IVec sums[rows][4] = {};
            const W* b = w + j*k;
            const int16_t* a = x + i*k;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (int t = 0; t < k; t += 4) {
                int16x4_t activation[rows];
                for (int r = 0; r < rows; ++r) activation[r] = vld1_s16(a + r*k + t);
                accumulate_neon<0>(sums, activation, b);
                accumulate_neon<2>(sums, activation, b + 32);
                b += 64;
            }
#else
            for (int t = 0; t < k; t += 2) {
                IVec activation[rows];
                for (int r = 0; r < rows; ++r) activation[r] = splat(pair(a + r*k + t));
                for (int c = 0; c < 4; ++c) {
                    const auto coeff = weight8(b + c*8);
                    for (int r = 0; r < rows; ++r) sums[r][c] = dot(activation[r], coeff, sums[r][c]);
                }
                b += 32;
            }
#endif
            for (int r = 0; r < rows && i+r < m; ++r) {
                for (int c = 0; c < 4; ++c) {
                    finish(y + (i+r)*n + j+c*4, sums[r][c], gain+j+c*4, scale[i+r], add);
                }
            }
        }
    }
}
#endif

template<class W>
void compute(int M, int N, int K, const float* A, const TensorView& B, const float* bias,
             float* C, bool add, int first, [[maybe_unused]] float* scratch, float eps) {
#if defined(__wasm__)
    constexpr int capacity = 16 * 1024;
#else
    constexpr int capacity = 40 * 768;
#endif
    alignas(64) int16_t input[capacity];
    alignas(64) float scales[40];
    const auto* data = reinterpret_cast<const float*>(B.data);
    const int block = static_cast<int>(data[1]);
    const auto* weights = reinterpret_cast<const W*>(data + 16 + K + B.shape[0]);
    const float* out_scale = data + 16 + K + first;
    const int available = std::min(40, capacity / K);
#if defined(__AVX512F__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const int chunk = available / 5 * 5;
#else
    const int chunk = M > available && available >= 12 ? available / 12 * 12 : available / 4 * 4;
#endif
    for (int base = 0; base < M;) {
        const int m = std::min(chunk, M - base);
        for (int i = 0; i < m; ++i) {
            const float* row = A + static_cast<size_t>(base + i) * K;
            auto encode = [&](auto unit) {
                auto* dst = input + i * K;
                constexpr bool plain = decltype(unit)::value;
                if (eps > 0.f) return quantize<W, plain, true>(row, data + 16, K, dst, data[0], eps);
                return quantize<W, plain, false>(row, data + 16, K, dst, data[0], eps);
            };
            scales[i] = data[3] ? encode(std::true_type{}) : encode(std::false_type{});
        }
        float* y = C + static_cast<size_t>(base) * N;
        base += m;
#if defined(__AVX2__)
        if (!bias && first % 16 == 0 && N % 16 == 0) {
            const int offset = first % block;
            const auto* w = weights + (first - offset) * K;
#if defined(__AVX512F__) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
            if (!offset && N % block == 0 && __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw")) {
                if (block == 64 && scratch && add && sparse512(m, N, K, input, w, scales, out_scale, y, scratch)) continue;
                if (m % 5) std::fill(input + m * K, input + ((m + 4) / 5 * 5) * K, int16_t(0));
                if (block == 64) vnni<4>(m, N, K, input, w, scales, out_scale, y, add);
                else vnni<1>(m, N, K, input, w, scales, out_scale, y, add);
                continue;
            }
#endif
            auto run = [&](auto mode) {
                constexpr bool dot = decltype(mode)::value;
                if (scratch && add && block == 16 &&
                    sparse<dot>(m, N, K, input, w, scales, out_scale, y, scratch)) return;
                avx2<dot>(m, N, K, block, offset, input, w, scales, out_scale, y, add);
            };
#if defined(MIKIRI_VNNI256)
            if (has_vnni256()) run(std::true_type{});
            else
#endif
            run(std::false_type{});
            continue;
        }
#elif defined(MIKIRI_COMPACT_128)
        if (!bias && block == 16 && first % 16 == 0 && N % 16 == 0) {
#if defined(__wasm_simd128__)
            if (scratch && add && sparse128(m, N, K, input, weights + first*K, scales, out_scale, y, scratch)) continue;
#endif
#if defined(MIKIRI_COMPACT_I8MM)
            if (data[4] == 8.0f) {
                detail::arm_matrix(m, N, K, input, weights + first*K, scales, out_scale, y, add);
                continue;
            }
#endif
            if (m % tile_rows) std::fill_n(input + m*K, (tile_rows - m % tile_rows)*K, int16_t{0});
            gemm128(m, N, K, input, weights + first*K, scales, out_scale, y, add);
            continue;
        }
#endif
        for (int r = 0; r < m; ++r) {
            for (int j = 0; j < N; ++j) {
                const int c = first + j;
                int64_t sum = 0;
#if defined(MIKIRI_COMPACT_I8MM)
                if (data[4] == 8.0f) {
                    const auto* w = weights + (c - c%16)*K + (c%16)*8;
                    for (int k = 0; k < K; ++k) sum += input[r*K + k] * w[(k/8)*128 + k%8];
                } else
#endif
                {
                    const auto* w = weights + (c - c % block) * K + (c % block) * 2;
                    for (int k = 0; k < K; k += 2) {
                        sum += input[r * K + k] * w[block * k];
                        sum += input[r * K + k + 1] * w[block * k + 1];
                    }
                }
                float v = static_cast<float>(sum) * (scales[r] * out_scale[j]);
                if (bias) v += bias[j];
                if (add) v += y[r * N + j];
                y[r * N + j] = v;
            }
        }
    }
}

inline void linear(int m, int n, int k, const float* x, const TensorView& w, const float* bias,
                   float* y, bool add, int first, float* scratch, float eps) {
    if (m < 0 || n < 0 || !w.data || reinterpret_cast<uintptr_t>(w.data) % 64 || w.nbytes < 64 || k <= 0 || k > 4096 ||
        k % 16 || w.shape[0] <= 0 || w.shape[0] > 65536 || first < 0) {
        throw std::runtime_error("mikiri: invalid compact matrix");
    }
    const auto* header = w.f32();
    const size_t count = static_cast<size_t>(w.shape[0]);
    const size_t bytes = (16 + k + count) * sizeof(float) + count * k * (header[2] == 2 ? 1 : 2);
    if (bytes != w.nbytes || !((header[1] == 16 && count % 16 == 0) || (header[1] == 64 && count % 64 == 0))) {
        throw std::runtime_error("mikiri: invalid compact layout");
    }
#if defined(MIKIRI_COMPACT_I8MM)
    if (header[4] == 8.f && (header[1] != 16.f || !detail::arm_i8mm())) {
        throw std::runtime_error("mikiri: incompatible ARM matrix layout");
    }
#endif
    if (header[2] == 2.0f) {
        compute<int8_t>(m, n, k, x, w, bias, y, add, first, scratch, eps);
    } else {
        compute<int16_t>(m, n, k, x, w, bias, y, add, first, scratch, eps);
    }
}

}
}
}

#undef MIKIRI_VNNI256
#undef MIKIRI_COMPACT_128
