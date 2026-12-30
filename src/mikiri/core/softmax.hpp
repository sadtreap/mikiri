#pragma once

#include <cmath>

#if defined(__MINGW64__) && defined(__MSVCRT_VERSION__) && __MSVCRT_VERSION__ == 0x700 && \
    !defined(_UCRT) && defined(__x86_64__) && defined(__GNUC__) && !defined(__clang__) && !defined(__FAST_MATH__)
#define MIKIRI_MINGW_SOFTMAX

#include "mikiri/core/x86.hpp"

namespace mikiri::detail {

inline bool can_vectorize_exp() {
    if (x86_level() == X86Level::baseline) return false;
    unsigned short cw;
    __asm__ __volatile__("fnstcw %0" : "=m"(cw));
    constexpr unsigned mask = 0xc00 | 0x200 | 0x3f;
    return (cw & mask) == (0x200 | 0x3f) &&
           (_mm_getcsr() & (_MM_ROUND_MASK | _MM_MASK_MASK)) == _MM_MASK_MASK;
}

__attribute__((target("avx2,fma")))
inline __m128 exp4(__m128 input) {
    const auto valid = _mm_and_ps(_mm_cmpge_ps(input, _mm_set1_ps(-80.0f)),
                                 _mm_cmple_ps(input, _mm_setzero_ps()));
    if (_mm_movemask_ps(valid) == 15) {
        const auto x = _mm256_cvtps_pd(input);
        const auto n = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(0x1.71547652b82fep+0)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const auto r = _mm256_fnmadd_pd(n, _mm256_set1_pd(0x1.62e42fefa39efp-1), x);
        const auto r2 = _mm256_mul_pd(r, r);
        const auto r4 = _mm256_mul_pd(r2, r2);
        const auto p0 = _mm256_add_pd(r, _mm256_set1_pd(1.0));
        const auto p1 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 6), _mm256_set1_pd(1.0 / 2));
        const auto p2 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 120), _mm256_set1_pd(1.0 / 24));
        const auto p3 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 5040), _mm256_set1_pd(1.0 / 720));
        const auto p4 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 362880), _mm256_set1_pd(1.0 / 40320));
        const auto p5 = _mm256_fmadd_pd(r, _mm256_set1_pd(1.0 / 39916800), _mm256_set1_pd(1.0 / 3628800));
        const auto a = _mm256_fmadd_pd(p1, r2, p0);
        const auto b = _mm256_fmadd_pd(p3, r2, p2);
        const auto c = _mm256_fmadd_pd(p5, r2, p4);
        const auto poly = _mm256_fmadd_pd(r4, _mm256_fmadd_pd(c, r4, b), a);
        const auto e = _mm256_slli_epi64(_mm256_cvtepi32_epi64(_mm256_cvtpd_epi32(n)), 52);
        const auto y = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(poly), e));

        const auto lo = _mm256_cvtpd_ps(_mm256_mul_pd(y, _mm256_set1_pd(1.0 - 0x1p-34)));
        const auto hi = _mm256_cvtpd_ps(_mm256_mul_pd(y, _mm256_set1_pd(1.0 + 0x1p-34)));
        if (_mm_movemask_ps(_mm_cmpeq_ps(lo, hi)) == 15) return lo;
    }
    alignas(16) float tmp[4];
    _mm_store_ps(tmp, input);
    for (float& v : tmp) v = std::exp(v);
    return _mm_load_ps(tmp);
}

__attribute__((target("avx2,fma"), noinline))
inline int exp_prefix(float* x, int count, float maximum, float& sum) {
    const auto shift = _mm_set1_ps(maximum);
    int i = 0;
    for (; i <= count - 4; i += 4) {
        const auto y = exp4(_mm_sub_ps(_mm_loadu_ps(x + i), shift));
        _mm_storeu_ps(x + i, y);
        for (int j = 0; j < 4; ++j) sum += x[i + j];
    }
    return i;
}

}
#endif
