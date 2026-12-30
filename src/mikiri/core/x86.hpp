#pragma once

#include <immintrin.h>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace mikiri::detail {

enum class X86Level { baseline, avx2, avx512 };

inline X86Level detect_x86_level() {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return X86Level::baseline;
    __cpuidex(regs, 1, 0);
    constexpr unsigned required = (1u << 12) | (1u << 27) | (1u << 28);
    if ((regs[2] & required) != required) return X86Level::baseline;
    const auto state = _xgetbv(0);
    __cpuidex(regs, 7, 0);
    if ((state & 0x6) == 0x6 && (regs[1] & (1u << 5))) {
        constexpr unsigned avx512 = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        if ((state & 0xe6) == 0xe6 && (regs[1] & avx512) == avx512) return X86Level::avx512;
        return X86Level::avx2;
    }
#else
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) {
        if (__builtin_cpu_supports("avx512f")) return X86Level::avx512;
        return X86Level::avx2;
    }
#endif
    return X86Level::baseline;
}

inline X86Level x86_level() {
    static const X86Level level = detect_x86_level();
    return level;
}

#if !defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2")))
#endif
inline void transpose_bf16_pairs(const __m256i (&block)[4], __m256i (&pairs)[4]) {
    __m256i a[4];
    for (int i = 0; i < 4; i += 2) {
        a[i] = _mm256_unpacklo_epi16(block[i], block[i + 1]);
        a[i + 1] = _mm256_unpackhi_epi16(block[i], block[i + 1]);
    }
    for (int i = 0; i < 2; ++i) {
        pairs[2 * i] = _mm256_unpacklo_epi32(a[i], a[i + 2]);
        pairs[2 * i + 1] = _mm256_unpackhi_epi32(a[i], a[i + 2]);
    }
}

}
