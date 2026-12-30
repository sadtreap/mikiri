#include "mikiri/core/sha256.hpp"

#include <algorithm>
#include <cstring>

#if !defined(__EMSCRIPTEN__) && !defined(_M_ARM64EC) && \
    ((defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))) || defined(_M_X64))
#define MIKIRI_X86_SHA
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif defined(__aarch64__) && !defined(__AARCH64EB__) && (defined(__linux__) || defined(__ARM_FEATURE_SHA2))
#define MIKIRI_ARM_SHA
#include <arm_neon.h>
#if !defined(__ARM_FEATURE_SHA2)
#include <sys/auxv.h>
#include <asm/hwcap.h>
#endif
#endif

namespace mikiri {
namespace {

constexpr uint32_t K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

uint32_t rotate_right(uint32_t x, unsigned n) {
    return (x >> n) | (x << (32 - n));
}

using State = std::array<uint32_t, 8>;

#if defined(MIKIRI_X86_SHA) && !defined(_MSC_VER)
__attribute__((always_inline))
#endif
inline void scalar_block(State& state, const uint8_t* block) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        const auto* p = block + i * 4;
        w[i] = (static_cast<uint32_t>(p[0]) << 24) | (static_cast<uint32_t>(p[1]) << 16)
             | (static_cast<uint32_t>(p[2]) << 8) | p[3];
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t x = w[i - 15], y = w[i - 2];
        const uint32_t s0 = rotate_right(x, 7) ^ rotate_right(x, 18) ^ (x >> 3);
        const uint32_t s1 = rotate_right(y, 17) ^ rotate_right(y, 19) ^ (y >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    auto [a, b, c, d, e, f, g, h] = state;
#if defined(MIKIRI_X86_SHA) && defined(__GNUC__)
#pragma GCC unroll 64
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
    for (int i = 0; i < 64; ++i) {
        const uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
        const uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
        const uint32_t t1 = h + sum1 + ((e & f) ^ (~e & g)) + K[i] + w[i];
        const uint32_t t2 = sum0 + ((a & b) ^ (a & c) ^ (b & c));
        h = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = b;
        b = a;
        a = t1 + t2;
    }
    const uint32_t result[] = {a, b, c, d, e, f, g, h};
    for (int i = 0; i < 8; ++i) state[i] += result[i];
}

#if defined(MIKIRI_X86_SHA)
#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("sha,ssse3")))
#endif
void sha_blocks(State& state, const uint8_t* p, size_t blocks) {
    auto abef = _mm_set_epi32(state[0], state[1], state[4], state[5]);
    auto cdgh = _mm_set_epi32(state[2], state[3], state[6], state[7]);
    const auto reverse = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    for (; blocks; --blocks, p += 64) {
        const auto saved_a = abef;
        const auto saved_c = cdgh;
        __m128i w[4];
        for (int i = 0; i < 4; ++i) {
            const auto data = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i * 16));
            w[i] = _mm_shuffle_epi8(data, reverse);
        }
        for (int i = 0; i < 64; i += 4) {
            const auto wk = _mm_add_epi32(w[0], _mm_loadu_si128(reinterpret_cast<const __m128i*>(K + i)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0e));
            if (i < 48) {
                const auto first = _mm_sha256msg1_epu32(w[0], w[1]);
                const auto prev = _mm_alignr_epi8(w[3], w[2], 4);
                w[0] = _mm_sha256msg2_epu32(_mm_add_epi32(first, prev), w[3]);
            }
            const auto next = w[0];
            w[0] = w[1];
            w[1] = w[2];
            w[2] = w[3];
            w[3] = next;
        }
        abef = _mm_add_epi32(abef, saved_a);
        cdgh = _mm_add_epi32(cdgh, saved_c);
    }
    const auto abcd = _mm_shuffle_epi32(_mm_unpackhi_epi64(abef, cdgh), 0xb1);
    const auto efgh = _mm_shuffle_epi32(_mm_unpacklo_epi64(abef, cdgh), 0xb1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()), abcd);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data() + 4), efgh);
}

bool has_sha() {
#if defined(_MSC_VER)
    int regs[4];
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    if (!(regs[2] & (1 << 9))) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 29)) != 0;
#else
    unsigned a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_SSSE3) &&
           __get_cpuid_count(7, 0, &a, &b, &c, &d) && (b & (1u << 29));
#endif
}
#elif defined(MIKIRI_ARM_SHA)
#if !defined(__ARM_FEATURE_SHA2)
#if defined(__clang__)
__attribute__((target("sha2")))
#else
__attribute__((target("+crypto")))
#endif
#endif
void sha_blocks(State& state, const uint8_t* p, size_t blocks) {
    auto abcd = vld1q_u32(state.data());
    auto efgh = vld1q_u32(state.data() + 4);
    for (; blocks; --blocks, p += 64) {
        const auto saved_a = abcd;
        const auto saved_e = efgh;
        uint32x4_t w[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + i * 16)));
        }
        for (int i = 0; i < 64; i += 4) {
            const auto wk = vaddq_u32(w[0], vld1q_u32(K + i));
            const auto prev = abcd;
            abcd = vsha256hq_u32(abcd, efgh, wk);
            efgh = vsha256h2q_u32(efgh, prev, wk);
            if (i < 48) w[0] = vsha256su1q_u32(vsha256su0q_u32(w[0], w[1]), w[2], w[3]);
            const auto next = w[0];
            w[0] = w[1];
            w[1] = w[2];
            w[2] = w[3];
            w[3] = next;
        }
        abcd = vaddq_u32(abcd, saved_a);
        efgh = vaddq_u32(efgh, saved_e);
    }
    vst1q_u32(state.data(), abcd);
    vst1q_u32(state.data() + 4, efgh);
}

bool has_sha() {
#if defined(__ARM_FEATURE_SHA2)
    return true;
#else
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
#endif
}
#endif

#if defined(MIKIRI_X86_SHA) && !defined(_MSC_VER)
__attribute__((target("bmi2")))
void bmi2_blocks(State& state, const uint8_t* p, size_t blocks) {
    for (; blocks; --blocks, p += 64) scalar_block(state, p);
}
#endif

void compress_blocks(State& state, const uint8_t* p, size_t blocks) {
#if defined(MIKIRI_X86_SHA) || defined(MIKIRI_ARM_SHA)
    static const bool hardware = has_sha();
    if (hardware) return sha_blocks(state, p, blocks);
#endif
#if defined(MIKIRI_X86_SHA) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("bmi2")) return bmi2_blocks(state, p, blocks);
#endif
    for (; blocks; --blocks, p += 64) scalar_block(state, p);
}

}

void Sha256::compress(const uint8_t* block) {
    compress_blocks(state_, block, 1);
}

void Sha256::update(const void* data, size_t bytes) {
    if (bytes == 0) return;
    auto src = static_cast<const uint8_t*>(data);
    const size_t used = bytes_ % 64;
    bytes_ += bytes;
    if (used) {
        const size_t take = std::min(bytes, 64 - used);
        std::memcpy(buffer_.data() + used, src, take);
        if (used + take == 64) compress(buffer_.data());
        src += take;
        bytes -= take;
    }
    if (bytes >= 64) {
        const size_t blocks = bytes / 64;
        compress_blocks(state_, src, blocks);
        src += blocks * 64;
        bytes -= blocks * 64;
    }
    if (bytes) std::memcpy(buffer_.data(), src, bytes);
}

Sha256::Digest Sha256::digest() const {
    Sha256 final = *this;
    uint8_t padding[72] = {0x80};
    const size_t length_offset = 64 - ((bytes_ + 8) % 64);
    const uint64_t bits = bytes_ * 8;
    for (int i = 0; i < 8; ++i) padding[length_offset + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    final.update(padding, length_offset + 8);
    Digest result;
    for (size_t i = 0; i < result.size(); ++i) {
        result[i] = static_cast<uint8_t>(final.state_[i / 4] >> (24 - 8 * (i % 4)));
    }
    return result;
}

}  // namespace mikiri
