#include "mikiri/core/gemm.hpp"

#include <algorithm>
#include <stdexcept>

#if defined(__APPLE__) && defined(__aarch64__) && !defined(MIKIRI_ACCELERATE)
#define MIKIRI_ACCELERATE 1
#endif

#if MIKIRI_ACCELERATE
#include <arm_neon.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <vector>
#elif defined(_MSC_VER) && defined(_M_X64) && !defined(__clang__)
#define MIKIRI_ORDERED_X86
#include <immintrin.h>
#elif defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__))
#define MIKIRI_SIMD_GEMM
#include "mikiri/core/x86.hpp"
#elif defined(__wasm_simd128__)
#define MIKIRI_SIMD_GEMM
#include <wasm_simd128.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#define MIKIRI_ORDERED_X86
#include <immintrin.h>
#endif

#include "mikiri/core/compact_gemm.hpp"

namespace mikiri {
namespace {

#if defined(MIKIRI_SIMD_GEMM)

#if defined(__wasm_simd128__)
using Vec = v128_t;
using Output = v128_t;
constexpr int lanes = 4;
constexpr int tile_rows = 2;
constexpr bool bias_first = false;

inline Vec load_vec(const float* p) { return wasm_v128_load(p); }
inline Vec load_vec(const uint16_t* p) {
    const Vec zero = wasm_i32x4_splat(0);
    const Vec bits = wasm_v128_load64_zero(p);
    return wasm_i16x8_shuffle(zero, bits, 0, 8, 0, 9, 0, 10, 0, 11);
}
inline void store_vec(float* p, Vec v) { wasm_v128_store(p, v); }
inline Vec madd(Vec x, Vec y, Vec sum) { return wasm_f32x4_add(sum, wasm_f32x4_mul(x, y)); }
inline float reduce(Vec v) {
    return wasm_f32x4_extract_lane(v, 0) + wasm_f32x4_extract_lane(v, 1) +
           wasm_f32x4_extract_lane(v, 2) + wasm_f32x4_extract_lane(v, 3);
}
inline Vec reduce_four(const Vec* s) {
    const Vec a = wasm_i32x4_shuffle(s[0], s[1], 0, 4, 1, 5);
    const Vec b = wasm_i32x4_shuffle(s[2], s[3], 0, 4, 1, 5);
    const Vec c = wasm_i32x4_shuffle(s[0], s[1], 2, 6, 3, 7);
    const Vec d = wasm_i32x4_shuffle(s[2], s[3], 2, 6, 3, 7);
    Vec result = wasm_f32x4_add(wasm_i32x4_shuffle(a, b, 0, 1, 4, 5),
                                 wasm_i32x4_shuffle(a, b, 2, 3, 6, 7));
    result = wasm_f32x4_add(result, wasm_i32x4_shuffle(c, d, 0, 1, 4, 5));
    return wasm_f32x4_add(result, wasm_i32x4_shuffle(c, d, 2, 3, 6, 7));
}
inline Output offset_vec(const float* bias) {
    return bias ? load_vec(bias) : wasm_f32x4_splat(0.0f);
}
inline void store_output(float* p, Output v) { wasm_v128_store(p, v); }
inline void write_four(float* dst, Vec dots, Vec bias, bool add, bool) {
    if (add) dots = wasm_f32x4_add(load_vec(dst), dots);
    store_vec(dst, wasm_f32x4_add(dots, bias));
}

#else
constexpr bool bias_first = true;
#if defined(__AVX512F__)
using Vec = __m512;
constexpr int lanes = 16;
constexpr int tile_rows = 4;

inline Vec load_vec(const float* p) { return _mm512_loadu_ps(p); }
inline Vec load_vec(const uint16_t* p) {
    const __m256i bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16));
}
inline void store_vec(float* p, Vec v) { _mm512_store_ps(p, v); }
inline Vec madd(Vec x, Vec y, Vec sum) { return _mm512_fmadd_ps(x, y, sum); }
inline float reduce(Vec v) { return _mm512_reduce_add_ps(v); }

inline __m128 reduce_four(const Vec* sums) {
    __m256 halves[4];
    for (int i = 0; i < 4; ++i) {
        const Vec x = sums[i];
        halves[i] = _mm256_add_ps(_mm512_castps512_ps256(x),
                                   _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(x), 1)));
    }
    __m128 q[4];
    for (int i = 0; i < 4; ++i) {
        q[i] = _mm_add_ps(_mm256_castps256_ps128(halves[i]), _mm256_extractf128_ps(halves[i], 1));
    }
    const __m128 lo = _mm_add_ps(_mm_shuffle_ps(q[0], q[1], 0x44), _mm_shuffle_ps(q[0], q[1], 0xee));
    const __m128 hi = _mm_add_ps(_mm_shuffle_ps(q[2], q[3], 0x44), _mm_shuffle_ps(q[2], q[3], 0xee));
    return _mm_add_ps(_mm_shuffle_ps(lo, hi, 0x88), _mm_shuffle_ps(lo, hi, 0xdd));
}
#else
using Vec = __m256;
constexpr int lanes = 8;
constexpr int tile_rows = 3;

inline Vec load_vec(const float* p) { return _mm256_loadu_ps(p); }
inline Vec load_vec(const uint16_t* p) {
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}
inline void store_vec(float* p, Vec v) { _mm256_store_ps(p, v); }
inline Vec madd(Vec x, Vec y, Vec sum) { return _mm256_fmadd_ps(x, y, sum); }
inline __m128 fold(Vec v) {
    return _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
}
inline float reduce(Vec v) {
    __m128 s = fold(v);
    s = _mm_add_ps(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehl_ps(s, s)));
}
inline __m128 reduce_four(const Vec* sums) {
    const __m128 lo = _mm_hadd_ps(fold(sums[0]), fold(sums[1]));
    const __m128 hi = _mm_hadd_ps(fold(sums[2]), fold(sums[3]));
    return _mm_hadd_ps(lo, hi);
}
#endif

using Output = __m128;
inline Output offset_vec(const float* bias) { return bias ? _mm_loadu_ps(bias) : _mm_setzero_ps(); }
inline void store_output(float* p, Output v) { _mm_storeu_ps(p, v); }

inline void write_four(float* dst, __m128 dots, __m128 bias, bool add, bool tail) {
    if (!add) _mm_storeu_ps(dst, _mm_add_ps(dots, bias));
    else if (tail) _mm_storeu_ps(dst, _mm_add_ps(_mm_add_ps(_mm_loadu_ps(dst), dots), bias));
    else _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), _mm_add_ps(dots, bias)));
}

#endif

inline float scalar(float w) { return w; }
inline float scalar(uint16_t w) { return bf16_to_f32(w); }

template<class W>
constexpr int k_step =
#if defined(__wasm_simd128__)
    sizeof(W) == 2 ? 8 :
#endif
    lanes;

#if defined(__AVX2__) && !defined(__AVX512F__)
constexpr bool interleave = true;
#else
constexpr bool interleave = false;
#endif

template<int Rows, int Step, bool Packed, class W>
inline void tile(int N, int K, const float* a, const W* b, const float* bias, float* c, bool add, int full) {
    Vec sums[Rows][4] = {};
    int depth = K;
    if constexpr (Step != 0) depth -= depth % Step;
#if defined(__AVX2__) && defined(__GNUC__)
#pragma GCC unroll 4
#endif
    for (int k = 0; k < depth; k += lanes) {
        Vec x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = load_vec(a + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < 4; ++j) {
            const size_t offset = Packed ? 4 * k + j * lanes : static_cast<size_t>(j) * K + k;
            const Vec w = load_vec(b + offset);
            for (int i = 0; i < Rows; ++i) sums[i][j] = madd(x[i], w, sums[i][j]);
        }
    }
    const Output offset = offset_vec(bias);
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
    for (int i = 0; i < Rows; ++i) {
        float* dst = c + static_cast<size_t>(i) * N;
        const Output dot = reduce_four(sums[i]);
        if constexpr (Step != 0) store_output(dst, dot);
        else write_four(dst, dot, offset, add, i >= full);
    }
}

#if defined(__AVX2__)
template<class W>
inline void prefetch_strip(const W*& next, int& remaining) {
    constexpr int line = 64 / sizeof(W);
    constexpr int burst = (lanes == 16 ? 24 : 8) * line;
    if (remaining < burst) return;
    for (int i = 0; i < burst; i += line) {
        _mm_prefetch(reinterpret_cast<const char*>(next + i), _MM_HINT_T0);
    }
    next += burst;
    remaining -= burst;
}
#endif

template<int Step, class W, class Source = W>
void panel(int M, int N, int K, const float* A, const W* B, const float* bias, float* C,
           bool add, int columns, int full, [[maybe_unused]] const Source* next = nullptr,
           [[maybe_unused]] int remaining = 0) {
    constexpr bool packed = interleave && Step == 0 && sizeof(W) == 4 && sizeof(Source) == 2;
    int m = 0;
    for (; m <= M - tile_rows; m += tile_rows) {
#if defined(__AVX2__)
        if constexpr (Step == 0 && sizeof(W) == 4) prefetch_strip(next, remaining);
#endif
        for (int j = 0; j < columns; j += 4) {
            tile<tile_rows, Step, packed>(N, K, A + static_cast<size_t>(m) * K, B + static_cast<size_t>(j) * K,
                                  bias ? bias + j : nullptr, C + static_cast<size_t>(m) * N + j, add, full - m);
        }
    }
    if (m == M) return;
    for (int j = 0; j < columns; j += 4) {
        const float* a = A + static_cast<size_t>(m) * K;
        const W* b = B + static_cast<size_t>(j) * K;
        const float* offset = bias ? bias + j : nullptr;
        float* c = C + static_cast<size_t>(m) * N + j;
        switch (M - m) {
            case 3: tile<3, Step, packed>(N, K, a, b, offset, c, add, full - m); break;
            case 2: tile<2, Step, packed>(N, K, a, b, offset, c, add, full - m); break;
            case 1: tile<1, Step, packed>(N, K, a, b, offset, c, add, full - m); break;
        }
    }
}

constexpr int prefix_cols = 16;

template<int Rows, bool Finish = false, class W>
void narrow(int N, int K, int begin, const float* A, const W* B, const float* bias, float* C, bool add,
            const float* prefix = nullptr, int count = 0) {
    for (int n = begin; n < (Finish ? count : N); ++n) {
        const W* b = B + static_cast<size_t>(n) * K;
        Vec sums[Rows] = {};
        int k = 0;
        const int end = k_step<W> == lanes ? K : K - K % k_step<W>;
        for (; k <= end - lanes; k += lanes) {
            if constexpr (!Finish) {
                const Vec w = load_vec(b + k);
                for (int i = 0; i < Rows; ++i) {
                    const Vec x = load_vec(A + static_cast<size_t>(i) * K + k);
                    sums[i] = madd(x, w, sums[i]);
                }
            }
        }
        float dots[Rows];
        for (int i = 0; i < Rows; ++i) dots[i] = Finish ? prefix[prefix_cols * i + n] : reduce(sums[i]);
        for (; k < K; ++k) {
            const float w = scalar(b[k]);
            for (int i = 0; i < Rows; ++i) dots[i] += A[static_cast<size_t>(i) * K + k] * w;
        }
        for (int i = 0; i < Rows; ++i) {
            float& out = C[static_cast<size_t>(i) * N + n];
            const float offset = bias ? bias[n] : 0.0f;
            if (!add) out = dots[i] + offset;
            else if constexpr (Rows == 4 && bias_first) out += dots[i] + offset;
            else out = out + dots[i] + offset;
        }
    }
}

template<bool Partial, class W>
void blocks(int M, int N, int K, const float* A, const W* B, const float* bias, float* C, bool add, int cols) {
    constexpr int max_panel = 8192;
    constexpr int block_rows = Partial ? 48 : 120;
    alignas(64) float weights[max_panel];
    alignas(64) float prefix[Partial ? block_rows * prefix_cols : 1];
    const int panel_cols = K <= max_panel / prefix_cols && (Partial || M >= 60) ? prefix_cols
                         : K <= max_panel / 8 ? 8 : 4;

    for (int mb = 0; mb < M;) {
        const int rows = std::min(M - mb, block_rows);
        const float* a = A + static_cast<size_t>(mb) * K;
        const int full = M - M % 4 - mb;
        for (int n = 0; n < cols; n += panel_cols) {
            const int count = std::min(cols - n, panel_cols);
            const W* b = B + static_cast<size_t>(n) * K;
            float* c = C + static_cast<size_t>(mb) * N + n;
            const float* offset = bias ? bias + n : nullptr;
            const auto project = [&](const auto* w) {
                if constexpr (!Partial) {
                    const int following = K <= max_panel / 4 ? std::min(cols - n - count, panel_cols) : 0;
                    const W* next = following ? b + count * K : nullptr;
                    panel<0>(rows, N, K, a, w, offset, c, add, count, full, next, following * K);
                } else {
                    panel<k_step<W>>(rows, prefix_cols, K, a, w, nullptr, prefix, false, count, rows);
                    int m = 0;
                    for (; m <= rows - 4; m += 4) {
                        narrow<4, true>(N, K, 0, a + static_cast<size_t>(m) * K, b, offset,
                                        c + static_cast<size_t>(m) * N, add, prefix + m * prefix_cols, count);
                    }
                    for (; m < rows; ++m) {
                        narrow<1, true>(N, K, 0, a + static_cast<size_t>(m) * K, b, offset,
                                        c + static_cast<size_t>(m) * N, add, prefix + m * prefix_cols, count);
                    }
                }
            };
            if constexpr (sizeof(W) == 2) {
                if (K <= max_panel / 4 && rows >= 6) {
                    if constexpr (interleave && !Partial) {
                        for (int j = 0; j < count; j += 4) {
                            for (int k = 0; k < K; k += lanes) {
                                for (int r = 0; r < 4; ++r) {
                                    store_vec(weights + j * K + 4 * k + r * lanes, load_vec(b + (j + r) * K + k));
                                }
                            }
                        }
                    } else {
                        int i = 0;
                        for (; i <= count * K - lanes; i += lanes) store_vec(weights + i, load_vec(b + i));
                        if constexpr (Partial) {
                            for (; i < count * K; ++i) weights[i] = scalar(b[i]);
                        }
                    }
                    project(weights);
                    continue;
                }
            }
            project(b);
        }
        mb += rows;
    }
}

template<class W>
void simd_gemm(int M, int N, int K, const float* A, const W* B, const float* bias, float* C, bool add) {
    const bool partial = K % k_step<W> != 0;
    const int cols = K > 0 && (!partial || K >= 48) ? N - N % 4 : 0;
    if (cols) {
        if (partial) blocks<true>(M, N, K, A, B, bias, C, add, cols);
        else blocks<false>(M, N, K, A, B, bias, C, add, cols);
    }
    if (cols == N) return;
    int m = 0;
    for (; m <= M - 4; m += 4) {
        narrow<4>(N, K, cols, A + static_cast<size_t>(m) * K, B, bias, C + static_cast<size_t>(m) * N, add);
    }
    for (; m < M; ++m) {
        narrow<1>(N, K, cols, A + static_cast<size_t>(m) * K, B, bias, C + static_cast<size_t>(m) * N, add);
    }
}

#if defined(__AVX2__) && !defined(__AVX512F__)
namespace sparse {
constexpr int columns = 16;
constexpr int row_block = 96;

inline void transpose_weights(const float* b, int k, float* tile) {
    for (int n = 0; n < columns; n += 8) {
        for (int d = 0; d < k; d += 8) {
            __m256 block[8], pairs[8];
            for (int i = 0; i < 8; i += 2) {
                const auto x = _mm256_loadu_ps(b + (n + i) * k + d);
                const auto y = _mm256_loadu_ps(b + (n + i + 1) * k + d);
                block[i] = _mm256_unpacklo_ps(x, y);
                block[i + 1] = _mm256_unpackhi_ps(x, y);
            }
            for (int i = 0; i < 8; i += 4) {
                pairs[i] = _mm256_shuffle_ps(block[i], block[i + 2], 0x44);
                pairs[i + 1] = _mm256_shuffle_ps(block[i], block[i + 2], 0xee);
                pairs[i + 2] = _mm256_shuffle_ps(block[i + 1], block[i + 3], 0x44);
                pairs[i + 3] = _mm256_shuffle_ps(block[i + 1], block[i + 3], 0xee);
            }
            for (int i = 0; i < 4; ++i) {
                auto* dst = tile + (d + i) * columns + n;
                _mm256_store_ps(dst, _mm256_permute2f128_ps(pairs[i], pairs[i + 4], 0x20));
                _mm256_store_ps(dst + 4 * columns, _mm256_permute2f128_ps(pairs[i], pairs[i + 4], 0x31));
            }
        }
    }
}

inline void transpose_weights(const uint16_t* b, int k, uint16_t* tile) {
    for (int d = 0; d < k; d += 8) {
        __m256i pairs[2][4];
        for (int half = 0; half < 2; ++half) {
            const auto* src = b + half * 8 * k + d;
            __m256i block[4];
            for (int i = 0; i < 4; ++i) {
                const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * k));
                const auto hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + (i + 4) * k));
                block[i] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            }
            detail::transpose_bf16_pairs(block, pairs[half]);
        }
        for (int i = 0; i < 4; ++i) {
            auto* dst = reinterpret_cast<__m256i*>(tile + (d + 2 * i) * columns);
            _mm256_store_si256(dst, _mm256_unpacklo_epi64(pairs[0][i], pairs[1][i]));
            _mm256_store_si256(dst + 1, _mm256_unpackhi_epi64(pairs[0][i], pairs[1][i]));
        }
    }
}

template<class W>
inline void project(const float* entries, const int* offsets, const W* w, int height, int stride, float* dst) {
    alignas(64) __m256 partial[8][3][2];
    for (int lane = 0; lane < 8; ++lane) {
        __m256 sum[3][2] = {};
#if defined(__GNUC__)
#pragma GCC unroll 2
#endif
        for (int t = offsets[lane]; t < offsets[lane + 1]; ++t) {
            const float* item = entries + 4 * t;
            int offset;
            std::memcpy(&offset, item, sizeof(offset));
            __m256 w0, w1;
            if constexpr (sizeof(W) == 4) {
                w0 = _mm256_load_ps(w + offset);
                w1 = _mm256_load_ps(w + offset + 8);
            } else {
                const auto weights = _mm256_load_si256(reinterpret_cast<const __m256i*>(w + offset));
                w0 = _mm256_castsi256_ps(_mm256_unpacklo_epi16(_mm256_setzero_si256(), weights));
                w1 = _mm256_castsi256_ps(_mm256_unpackhi_epi16(_mm256_setzero_si256(), weights));
            }
            for (int i = 0; i < 3; ++i) {
                const auto a = _mm256_broadcast_ss(item + 1 + i);
                sum[i][0] = _mm256_fmadd_ps(a, w0, sum[i][0]);
                sum[i][1] = _mm256_fmadd_ps(a, w1, sum[i][1]);
            }
        }
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j) partial[lane][i][j] = sum[i][j];
    }
    for (int i = 0; i < height; ++i) {
        for (int j = 0; j < 2; ++j) {
            auto fold = [&](int l) { return _mm256_add_ps(partial[l][i][j], partial[l + 4][i][j]); };
            auto sum = _mm256_add_ps(_mm256_add_ps(fold(0), fold(1)), _mm256_add_ps(fold(2), fold(3)));
            float* out = dst + i * stride + j * 8;
            sum = _mm256_add_ps(sum, _mm256_setzero_ps());
            _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), sum));
        }
    }
}

template<class W>
int run(int M, int N, int K, const float* A, const W* B, float* C, float* entries) {
    constexpr int max_depth = 32768 / columns / sizeof(W);
    if (K > max_depth || K < 128 || N < 64 || K % 8 || N % columns) return 0;
    static_assert(sizeof(int) == sizeof(float));
    alignas(64) W weights[max_depth * columns];
    int offsets[row_block / 3 * 8 + 1];
    const size_t budget = static_cast<size_t>(M) * N / 4;
    int m = 0;
    while (M - m >= 12) {
        const int rows = std::min(M - m, row_block);
        int count = 0;
        for (int r = 0; r < rows; r += 3) {
            const float* a = A + static_cast<size_t>(m + r) * K;
            const float* b = r + 1 < rows ? a + K : a;
            const float* c = r + 2 < rows ? b + K : b;
            if (static_cast<size_t>(count + K) > budget) return m;
            for (int lane = 0; lane < 8; ++lane) {
                offsets[(r / 3) * 8 + lane] = count;
                for (int d = lane; d < K; d += 8) {
                    float* item = entries + 4 * count;
                    int offset = d * columns;
                    std::memcpy(item, &offset, sizeof(offset));
                    item[1] = a[d];
                    item[2] = b[d];
                    item[3] = c[d];
                    uint32_t ai, bi, ci;
                    std::memcpy(&ai, a + d, 4);
                    std::memcpy(&bi, b + d, 4);
                    std::memcpy(&ci, c + d, 4);
                    count += (ai | bi | ci) != 0;
                }
            }
            if (r >= 3 && count * 5 > 3 * (r / 3 + 1) * K) return m;
        }
        offsets[((rows + 2) / 3) * 8] = count;
        for (int n = 0; n < N; n += columns) {
            const W* strip = B + static_cast<size_t>(n) * K;
            transpose_weights(strip, K, weights);
            const W* next = strip + columns * K;
            int remaining = n + columns < N ? columns * K : 0;
            for (int r = 0; r < rows; r += 3) {
                prefetch_strip(next, remaining);
                project(entries, offsets + r / 3 * 8, weights, std::min(3, rows - r), N,
                        C + static_cast<size_t>(m + r) * N + n);
            }
        }
        m += rows;
    }
    return m;
}
}
#endif

#elif defined(__aarch64__) && defined(__ARM_NEON)
// AArch64 (Apple Silicon and others). The same Rows x Columns register tile as the AVX-512 kernels: each
// accumulator holds four partial sums of one dot product, each activation vector is reused across Columns
// and each widened weight vector across Rows. A 4 x 4 tile keeps 16 independent FMA chains in flight.
inline float32x4_t widen_bf16x4(uint16x4_t bits) {
    return vreinterpretq_f32_u32(vshll_n_u16(bits, 16));
}

struct F32Weights {
    using Element = float;
    static float32x4_t load(const float* p) { return vld1q_f32(p); }
    static float scalar(float v) { return v; }
};

struct BF16Weights {
    using Element = uint16_t;
    static float32x4_t load(const uint16_t* p) { return widen_bf16x4(vld1_u16(p)); }
    static float scalar(uint16_t v) { return bf16_to_f32(v); }
};

template<class W, int Rows, int Columns>
inline void neon_tile(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    float32x4_t sums[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) sums[i][j] = vdupq_n_f32(0.0f);
    }
    int32_t k = 0;
    for (; k + 4 <= K; k += 4) {
        float32x4_t x[Rows];
        for (int i = 0; i < Rows; ++i) x[i] = vld1q_f32(A + static_cast<size_t>(i) * K + k);
        for (int j = 0; j < Columns; ++j) {
            const float32x4_t w = W::load(B + static_cast<size_t>(j) * K + k);
            for (int i = 0; i < Rows; ++i) sums[i][j] = vfmaq_f32(sums[i][j], x[i], w);
        }
    }
    float dots[Rows][Columns];
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) dots[i][j] = vaddvq_f32(sums[i][j]);
    }
    for (; k < K; ++k) {
        for (int j = 0; j < Columns; ++j) {
            const float w = W::scalar(B[static_cast<size_t>(j) * K + k]);
            for (int i = 0; i < Rows; ++i) dots[i][j] += A[static_cast<size_t>(i) * K + k] * w;
        }
    }
    for (int i = 0; i < Rows; ++i) {
        for (int j = 0; j < Columns; ++j) {
            const float offset = bias ? bias[j] : 0.0f;
            float& out = C[static_cast<size_t>(i) * N + j];
            out = add_to_c ? out + (dots[i][j] + offset) : dots[i][j] + offset;
        }
    }
}

template<class W, int Rows>
void neon_rows(
    int32_t N, int32_t K, const float* A, const typename W::Element* B,
    const float* bias, float* C, bool add_to_c
) {
    constexpr int columns = 4;
    int32_t n = 0;
    for (; n + columns <= N; n += columns) {
        neon_tile<W, Rows, columns>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
    for (; n < N; ++n) {
        neon_tile<W, Rows, 1>(N, K, A, B + static_cast<size_t>(n) * K, bias ? bias + n : nullptr, C + n, add_to_c);
    }
}

template<int Rows>
inline void neon_panel(int N, int K, const float* a, const float* b, const float* bias,
                       float* c, bool add) {
    float32x4_t sums[Rows][4] = {};
    for (int k = 0; k < K; k += 4) {
        float32x4_t x[Rows];
        for (int r = 0; r < Rows; ++r) x[r] = vld1q_f32(a + r * K + k);
        for (int j = 0; j < 4; ++j) {
            const auto w = vld1q_f32(b + k * 4 + j * 4);
            for (int r = 0; r < Rows; ++r) sums[r][j] = vfmaq_f32(sums[r][j], x[r], w);
        }
    }
    const auto offset = bias ? vld1q_f32(bias) : vdupq_n_f32(0.f);
    for (int r = 0; r < Rows; ++r) {
        const auto lo = vpaddq_f32(sums[r][0], sums[r][1]);
        const auto hi = vpaddq_f32(sums[r][2], sums[r][3]);
        auto dots = vaddq_f32(vpaddq_f32(lo, hi), offset);
        if (add) dots = vaddq_f32(vld1q_f32(c + static_cast<size_t>(r) * N), dots);
        vst1q_f32(c + static_cast<size_t>(r) * N, dots);
    }
}

template<int Rows>
inline void neon_strip(int& m, int M, int count, int N, int K, const float* A, const float* panel,
                       const float* bias, float* C, bool add) {
    for (; m <= M - Rows; m += Rows) {
        for (int j = 0; j < count; j += 4) {
            neon_panel<Rows>(N, K, A + static_cast<size_t>(m) * K, panel + j * K, bias ? bias + j : nullptr,
                             C + static_cast<size_t>(m) * N + j, add);
        }
    }
}

template<class W>
void neon_blocks(int M, int N, int K, const float* A, const typename W::Element* B,
                 const float* bias, float* C, bool add) {
    alignas(64) float panel[8192];
    const int cols = K > 8192 / 8 ? 4 : 8;
    for (int n = 0; n < N;) {
        const auto* b = B + static_cast<size_t>(n) * K;
        const int count = std::min(cols, N - n);
        for (int j = 0; j < count; j += 4) {
            for (int k = 0; k < K; k += 4) {
                for (int i = 0; i < 4; ++i) {
                    vst1q_f32(panel + j * K + 4 * k + 4 * i, W::load(b + (j + i) * K + k));
                }
            }
        }
        int m = 0;
        const float* offset = bias ? bias + n : nullptr;
        neon_strip<6>(m, M, count, N, K, A, panel, offset, C + n, add);
        neon_strip<3>(m, M, count, N, K, A, panel, offset, C + n, add);
        neon_strip<1>(m, M, count, N, K, A, panel, offset, C + n, add);
        n += count;
    }
}

template<class W>
void neon_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const typename W::Element* B, const float* bias, float* C, bool add_to_c
) {
    for (; M >= 4; M -= 4) {
        neon_rows<W, 4>(N, K, A, B, bias, C, add_to_c);
        A += 4 * static_cast<size_t>(K);
        C += 4 * static_cast<size_t>(N);
    }
    switch (M) {
        case 3: neon_rows<W, 3>(N, K, A, B, bias, C, add_to_c); break;
        case 2: neon_rows<W, 2>(N, K, A, B, bias, C, add_to_c); break;
        case 1: neon_rows<W, 1>(N, K, A, B, bias, C, add_to_c); break;
    }
}

#if MIKIRI_ACCELERATE
const float* widened_weights(const uint16_t* B, size_t count) {
    // SGEMM needs FP32. Reuse the buffer across calls, but always read the current weights.
    thread_local std::vector<float> scratch;
    if (scratch.size() < count) scratch.resize(count);
    for (size_t i = 0; i < count; ++i) scratch[i] = bf16_to_f32(B[i]);
    return scratch.data();
}

void accelerate_gemm(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    if (M <= 0 || N <= 0) return;
    if (K <= 0) {
        for (int32_t m = 0; m < M; ++m) {
            for (int32_t n = 0; n < N; ++n) {
                float& out = C[static_cast<size_t>(m) * N + n];
                const float offset = bias ? bias[n] : 0.0f;
                out = add_to_c ? out + offset : offset;
            }
        }
        return;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0f, A, K, B, K, add_to_c ? 1.0f : 0.0f, C, N);
    if (bias) {
        for (int32_t m = 0; m < M; ++m) vDSP_vadd(C + static_cast<size_t>(m) * N, 1, bias, 1, C + static_cast<size_t>(m) * N, 1, N);
    }
}

void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    accelerate_gemm(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    const size_t count = M > 0 && N > 0 && K > 0 ? static_cast<size_t>(N) * K : 0;
    accelerate_gemm(M, N, K, A, count ? widened_weights(B, count) : nullptr, bias, C, add_to_c);
}
#else
void gemm_nt_f32_f32_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const float* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<F32Weights>(M, N, K, A, B, bias, C, add_to_c);
}

void gemm_nt_f32_bf16_impl(
    int32_t M, int32_t N, int32_t K,
    const float* A, const uint16_t* B, const float* bias, float* C, bool add_to_c
) {
    neon_gemm<BF16Weights>(M, N, K, A, B, bias, C, add_to_c);
}
#endif

#else
#if defined(_MSC_VER) && !defined(__clang__)
#pragma fp_contract(off)
#endif
inline float scalar(float w) { return w; }
inline float scalar(uint16_t w) { return bf16_to_f32(w); }

#if defined(MIKIRI_ORDERED_X86)
#if defined(__AVX512F__)
using Vec = __m512;
inline Vec splat(float x) { return _mm512_set1_ps(x); }
inline Vec load_vec(const float* p) { return _mm512_load_ps(p); }
inline void store_vec(float* p, Vec x) { _mm512_store_ps(p, x); }
inline Vec madd(Vec x, Vec y, Vec z) { return _mm512_add_ps(z, _mm512_mul_ps(x, y)); }
#elif defined(__AVX2__)
using Vec = __m256;
inline Vec splat(float x) { return _mm256_set1_ps(x); }
inline Vec load_vec(const float* p) { return _mm256_load_ps(p); }
inline void store_vec(float* p, Vec x) { _mm256_store_ps(p, x); }
inline Vec madd(Vec x, Vec y, Vec z) { return _mm256_add_ps(z, _mm256_mul_ps(x, y)); }
#else
using Vec = __m128;
inline Vec splat(float x) { return _mm_set1_ps(x); }
inline Vec load_vec(const float* p) { return _mm_load_ps(p); }
inline void store_vec(float* p, Vec x) { _mm_store_ps(p, x); }
inline Vec madd(Vec x, Vec y, Vec z) { return _mm_add_ps(z, _mm_mul_ps(x, y)); }
#endif
constexpr int lanes = sizeof(Vec) / sizeof(float);
constexpr int width = lanes * 2;
using PanelRow = float[width];

inline __m128 load_four(const float* p) { return _mm_loadu_ps(p); }
inline __m128 load_four(const uint16_t* p) {
    const __m128i bits = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    return _mm_castsi128_ps(_mm_unpacklo_epi16(_mm_setzero_si128(), bits));
}

template<int Rows>
inline void accumulate(const float* a, int K, const PanelRow* w, int len, PanelRow* results) {
    Vec lo[Rows], hi[Rows];
    for (int i = 0; i < Rows; ++i) {
        lo[i] = load_vec(results[i]);
        hi[i] = load_vec(results[i] + lanes);
    }
    for (int k = 0; k < len; ++k) {
        const Vec w0 = load_vec(w[k]);
        const Vec w1 = load_vec(w[k] + lanes);
        for (int i = 0; i < Rows; ++i) {
            const Vec x = splat(a[static_cast<size_t>(i) * K + k]);
            lo[i] = madd(x, w0, lo[i]);
            hi[i] = madd(x, w1, hi[i]);
        }
    }
    for (int i = 0; i < Rows; ++i) {
        store_vec(results[i], lo[i]);
        store_vec(results[i] + lanes, hi[i]);
    }
}
#endif

template<class W>
void ordered_gemm(int M, int N, int K, const float* A, const W* B, const float* bias,
                  float* C, bool add) {
    const int full = M - M % 4;
    int n = 0;
#if defined(MIKIRI_ORDERED_X86)
    constexpr int block = 4096 / width;
    alignas(64) PanelRow weights[block];
    for (; n <= N - width; n += width) {
        for (int m = 0; m < M;) {
            constexpr int height = 60;
            alignas(64) PanelRow sums[height] = {};
            const int count = std::min(height, M - m);
            for (int k = 0; k < K;) {
                const int len = std::min(block, K - k);
                for (int j = 0; j < width; j += 4) {
                    const W* src = B + static_cast<size_t>(n + j) * K + k;
                    int i = 0;
                    for (; i <= len - 4; i += 4) {
                        __m128 a = load_four(src + i);
                        __m128 b = load_four(src + i + K);
                        __m128 c = load_four(src + i + 2 * static_cast<size_t>(K));
                        __m128 d = load_four(src + i + 3 * static_cast<size_t>(K));
                        _MM_TRANSPOSE4_PS(a, b, c, d);
                        _mm_store_ps(weights[i] + j, a);
                        _mm_store_ps(weights[i + 1] + j, b);
                        _mm_store_ps(weights[i + 2] + j, c);
                        _mm_store_ps(weights[i + 3] + j, d);
                    }
                    for (; i < len; ++i) {
                        for (int h = 0; h < 4; ++h) weights[i][j + h] = scalar(src[i + static_cast<size_t>(h) * K]);
                    }
                }
                const float* x = A + static_cast<size_t>(m) * K + k;
                int i = 0;
                for (; i <= count - 6; i += 6) accumulate<6>(x + static_cast<size_t>(i) * K, K, weights, len, sums + i);
                if (i <= count - 3) {
                    accumulate<3>(x + static_cast<size_t>(i) * K, K, weights, len, sums + i);
                    i += 3;
                }
                for (; i < count; ++i) accumulate<1>(x + static_cast<size_t>(i) * K, K, weights, len, sums + i);
                k += len;
            }
            for (int i = 0; i < count; ++i) {
                float* dest = C + static_cast<size_t>(m + i) * N + n;
                for (int j = 0; j < width; ++j) {
                    const float dot = sums[i][j], offset = bias ? bias[n + j] : 0.0f;
                    if (!add) dest[j] = dot + offset;
                    else if (m + i < full) dest[j] += dot + offset;
                    else dest[j] = dest[j] + dot + offset;
                }
            }
            m += count;
        }
    }
#endif
    for (; n < N; ++n) {
        const W* w = B + static_cast<size_t>(n) * K;
        const float offset = bias ? bias[n] : 0.0f;
        for (int m = 0; m < M; ++m) {
            const float* x = A + static_cast<size_t>(m) * K;
            float dot = 0.0f;
            for (int k = 0; k < K; ++k) dot += x[k] * scalar(w[k]);
            float& out = C[static_cast<size_t>(m) * N + n];
            if (!add) out = dot + offset;
            else if (m < full) out += dot + offset;
            else out = out + dot + offset;
        }
    }
}

#endif

#if defined(__aarch64__) && defined(__ARM_NEON)
#if defined(__aarch64__) && defined(__GNUC__)
__attribute__((noinline))
#endif
void project_rows(int32_t M, int32_t N, int32_t K, const float* A, const TensorView& B,
                  const float* bias, float* C, bool add_to_c, size_t offset) {
    if (B.dtype == DType::BF16) {
        gemm_nt_f32_bf16_impl(M, N, K, A, B.bf16() + offset, bias, C, add_to_c);
    } else {
        gemm_nt_f32_f32_impl(M, N, K, A, B.f32() + offset, bias, C, add_to_c);
    }
}
#endif

}  // namespace

#ifndef MIKIRI_GEMM
void linear_f32(
    int32_t M, int32_t N, int32_t K, const float* A, const TensorView& B,
    const float* bias, float* C, bool add_to_c
) {
    detail::linear(M, N, K, A, B, bias, C, add_to_c);
}
#define MIKIRI_GEMM detail::linear
#define MIKIRI_PROJECT detail::project
#else
#define MIKIRI_PROJECT MIKIRI_GEMM
#endif

void MIKIRI_PROJECT(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c,
    int32_t first_weight, [[maybe_unused]] float* relu_scratch, float rms_eps
) {
    if (B.shape.size() != 2 || B.shape[1] != K ||
        (first_weight < 0 ? B.shape[0] != N : static_cast<int64_t>(first_weight) + N > B.shape[0])) {
        throw std::runtime_error("mikiri: linear_f32 weight shape mismatch");
    }
    if (B.dtype == DType::Quantized) {
        compact::linear(M, N, K, A, B, bias, C, add_to_c, std::max(0, first_weight), relu_scratch, rms_eps);
        return;
    }
    if (B.dtype != DType::BF16 && B.dtype != DType::F32) {
        throw std::runtime_error("mikiri: unsupported weight dtype in linear_f32");
    }
    const size_t offset = first_weight > 0 ? static_cast<size_t>(first_weight) * K : 0;
#if defined(MIKIRI_SIMD_GEMM)
#if defined(__AVX2__) && !defined(__AVX512F__)
    if (relu_scratch && add_to_c && !bias) {
        const int done = B.dtype == DType::F32
            ? sparse::run(M, N, K, A, B.f32() + offset, C, relu_scratch)
            : sparse::run(M, N, K, A, B.bf16() + offset, C, relu_scratch);
        if (done == M) return;
        A += static_cast<size_t>(done) * K;
        C += static_cast<size_t>(done) * N;
        M -= done;
    }
#endif
    if (B.dtype == DType::BF16) simd_gemm(M, N, K, A, B.bf16() + offset, bias, C, add_to_c);
    else simd_gemm(M, N, K, A, B.f32() + offset, bias, C, add_to_c);
#elif defined(__aarch64__) && defined(__ARM_NEON)
#if !MIKIRI_ACCELERATE
    if (M >= 6 && N > 0 && N % 4 == 0 && K > 0 && K <= 2048 && K % 4 == 0) {
        if (B.dtype == DType::BF16) neon_blocks<BF16Weights>(M, N, K, A, B.bf16() + offset, bias, C, add_to_c);
        else neon_blocks<F32Weights>(M, N, K, A, B.f32() + offset, bias, C, add_to_c);
        return;
    }
#endif
    project_rows(M, N, K, A, B, bias, C, add_to_c, offset);
#else
    if (B.dtype == DType::BF16) ordered_gemm(M, N, K, A, B.bf16() + offset, bias, C, add_to_c);
    else ordered_gemm(M, N, K, A, B.f32() + offset, bias, C, add_to_c);
#endif
}

void MIKIRI_GEMM(
    int32_t M, int32_t N, int32_t K, const float* A, const TensorView& B, const float* bias,
    float* C, bool add_to_c, int32_t first_weight, float* relu_scratch
) {
    MIKIRI_PROJECT(M, N, K, A, B, bias, C, add_to_c, first_weight, relu_scratch, 0.0f);
}

}  // namespace mikiri
