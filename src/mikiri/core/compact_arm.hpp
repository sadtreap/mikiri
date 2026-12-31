#pragma once

#if defined(__aarch64__) && defined(__ARM_NEON)

#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <cstring>

#if defined(__AARCH64EL__) && defined(__ARM_FEATURE_MATMUL_INT8)
#define MIKIRI_COMPACT_I8MM
#elif defined(__AARCH64EL__) && defined(__linux__) && \
      ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11) || (defined(__clang__) && __clang_major__ >= 16))
#include <asm/hwcap.h>
#include <sys/auxv.h>
#if defined(HWCAP2_I8MM)
#define MIKIRI_COMPACT_I8MM
#endif
#endif

namespace mikiri::detail {

inline void arm_store(float* y, int32x4_t v, const float* scale, float factor, bool add) {
    const auto f = vmulq_n_f32(vld1q_f32(scale), factor);
    const auto a = vcvtq_f32_s32(v);
    vst1q_f32(y, add ? vfmaq_f32(vld1q_f32(y), a, f) : vmulq_f32(a, f));
}

#if defined(MIKIRI_COMPACT_I8MM)
inline bool arm_i8mm() {
#if defined(__ARM_FEATURE_MATMUL_INT8)
    return true;
#else
    return (getauxval(AT_HWCAP2) & HWCAP2_I8MM) != 0;
#endif
}

template<class W>
inline void arm_repack(W* data, size_t count) {
    W tile[128];
    for (size_t i = 0; i < count; i += 128) {
        std::memcpy(tile, data + i, sizeof(tile));
        for (int j = 0; j < 16; ++j) {
            for (int p = 0; p < 4; ++p) {
                std::memcpy(data + i + j*8 + p*2, tile + p*32 + j*2, 2 * sizeof(W));
            }
        }
    }
}

template<class W>
#if !defined(__ARM_FEATURE_MATMUL_INT8)
__attribute__((target("arch=armv8.2-a+i8mm")))
#endif
inline void arm_matrix(int m, int n, int k, const int16_t* x, const W* w,
                       const float* scale, const float* gain, float* y, bool add) {
    constexpr int cols = sizeof(W) == 1 ? 8 : 4;
    for (int j = 0; j < n; j += 2*cols) {
        const W* base = w + (j - j%16)*k + (j%16)*8;
        for (int i = 0; i < m; i += 2) {
            int32x4_t low[cols] = {}, high[cols] = {}, forward[cols] = {}, reverse[cols] = {};
            const int16_t* top = x + i*k;
            const int16_t* bottom = i + 1 < m ? top + k : top;
            for (int d = 0; d < k; d += 8) {
                const auto* b = base + d*16;
                const auto a0 = vreinterpretq_u8_s16(vld1q_s16(top + d));
                const auto a1 = vreinterpretq_u8_s16(vld1q_s16(bottom + d));
                const auto u = vuzp1q_u8(a0, a1);
                const auto v = vreinterpretq_s8_u8(vuzp2q_u8(a0, a1));
                for (int c = 0; c < cols; ++c) {
                    if constexpr (sizeof(W) == 1) {
                        const auto rhs = vld1q_s8(b + 16*c);
                        low[c] = vusmmlaq_s32(low[c], u, rhs);
                        high[c] = vmmlaq_s32(high[c], v, rhs);
                    } else {
                        const auto z = vld2q_u8(reinterpret_cast<const uint8_t*>(b + 16*c));
                        const auto lo = z.val[0];
                        const auto hi = vreinterpretq_s8_u8(z.val[1]);
                        low[c] = vreinterpretq_s32_u32(vmmlaq_u32(vreinterpretq_u32_s32(low[c]), u, lo));
                        high[c] = vmmlaq_s32(high[c], v, hi);
                        forward[c] = vusmmlaq_s32(forward[c], u, hi);
                        reverse[c] = vusmmlaq_s32(reverse[c], lo, v);
                    }
                }
            }
            auto merge = [&](int c) {
                auto upper = high[c];
                if constexpr (sizeof(W) == 2) {
                    const auto r = reverse[c];
                    const auto middle = vaddq_s32(forward[c], vzip1q_s32(r, vextq_s32(r, r, 2)));
                    upper = vaddq_s32(middle, vshlq_n_s32(upper, 8));
                }
                return vreinterpretq_s64_s32(vaddq_s32(low[c], vshlq_n_s32(upper, 8)));
            };
            for (int c = 0; c < cols; c += 2) {
                const auto a = merge(c), z = merge(c+1);
                float* dst = y + i*n + j + c*2;
                const float* factors = gain + j + c*2;
                arm_store(dst, vreinterpretq_s32_s64(vzip1q_s64(a, z)), factors, scale[i], add);
                if (i + 1 < m) arm_store(dst + n, vreinterpretq_s32_s64(vzip2q_s64(a, z)), factors, scale[i+1], add);
            }
        }
    }
}
#endif

inline void arm_softmax(float* scores, int count) {
    const int n = (count + 3) & -4;
    for (int j = count; j < n; ++j) scores[j] = -1.e30f;
    auto max = vld1q_f32(scores);
    for (int i = 4; i < n; i += 4) max = vmaxq_f32(max, vld1q_f32(scores+i));
    max = vdupq_n_f32(vmaxvq_f32(max));
    auto sum = vdupq_n_f32(0.f);
    for (int i = 0; i < n; i += 4) {
        auto x = vmaxq_f32(vdupq_n_f32(-87.f), vsubq_f32(vld1q_f32(scores+i), max));
        auto k = vrndnq_f32(vmulq_n_f32(x, 1.442695040889f));
        auto r = vfmsq_n_f32(x, k, 0.693145751953125f);
        r = vfmsq_n_f32(r, k, 1.428606765330187e-6f);
        auto p = vdupq_n_f32(1.f/5040);
        p = vfmaq_f32(vdupq_n_f32(1.f/720), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.f/120), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.f/24), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.f/6), p, r);
        p = vfmaq_f32(vdupq_n_f32(.5f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.f), p, r);
        const auto e = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
        const auto v = vmulq_f32(p, vreinterpretq_f32_s32(vshlq_n_s32(e, 23)));
        vst1q_f32(scores+i, v);
        sum = vaddq_f32(sum, v);
    }
    const float inv = 1.f / vaddvq_f32(sum);
    for (int i = 0; i < n; i += 4) vst1q_f32(scores+i, vmulq_n_f32(vld1q_f32(scores+i), inv));
}

template<int R>
inline void arm_queries(int rows, const float* q, int q_stride, const float* keys, size_t pitch,
                        const float* values, int v_stride, int count, float* out, int out_stride) {
    alignas(16) float hist[R*128];
    for (int base = 0; base < rows; base += R) {
        const int active = std::min(R, rows - base);
        const float* ptr[R];
        for (int i = 0; i < R; ++i) ptr[i] = q + static_cast<size_t>(base+std::min(active-1, i))*q_stride;
        for (int j = 0;; j = std::min(j+16, count-16)) {
            float32x4_t acc[R][4] = {};
            for (int d = 0; d < 64; ++d) {
                const auto* row = keys + d*pitch + j;
                float32x4_t k[4];
                for (int c = 0; c < 4; ++c) k[c] = vld1q_f32(row + 4*c);
                for (int i = 0; i < R; ++i) {
                    const float x = ptr[i][d];
                    for (int c = 0; c < 4; ++c) acc[i][c] = vfmaq_n_f32(acc[i][c], k[c], x);
                }
            }
            for (int i = 0; i < R; ++i) {
                for (int c = 0; c < 4; ++c) vst1q_f32(hist + i*128 + j + 4*c, vmulq_n_f32(acc[i][c], .125f));
            }
            if (j+16 == count) break;
        }
        for (int i = 0; i < R; ++i) arm_softmax(hist + i*128, count);
        for (int d = 0; d < 64; d += 16) {
            float32x4_t acc[R][4] = {};
            for (int j = 0; j < count; ++j) {
                const auto* row = values + static_cast<size_t>(j) * v_stride + d;
                float32x4_t v[4];
                for (int c = 0; c < 4; ++c) v[c] = vld1q_f32(row + 4*c);
                for (int i = 0; i < R; ++i) {
                    const float p = hist[i*128 + j];
                    for (int c = 0; c < 4; ++c) acc[i][c] = vfmaq_n_f32(acc[i][c], v[c], p);
                }
            }
            for (int i = 0; i < active; ++i) {
                float* dst = out + static_cast<size_t>(base+i)*out_stride + d;
                for (int c = 0; c < 4; ++c) vst1q_f32(dst+4*c, acc[i][c]);
            }
        }
    }
}
}
#endif
