#pragma once

#include "mikiri/core/model.hpp"
#include "mikiri/core/compact_arm.hpp"

#if defined(__x86_64__) || defined(_M_X64)
#include "mikiri/core/x86.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace mikiri::detail {

struct CompactTensor {
    uint32_t rows;
    uint32_t cols;
    uint32_t bits;
    uint32_t matrix;
};

inline CompactTensor compact_shape(const TensorView& t) {
    CompactTensor s{};
    if (t.shape.size() != 1 || t.nbytes < sizeof(s)) throw std::runtime_error("mikiri: invalid packed tensor");
    std::memcpy(&s, t.data, sizeof(s));
    if (!s.rows || !s.cols || s.rows > 65536 || s.cols > 4096 || s.cols % 16 ||
        s.bits < 4 || s.bits > 15 || s.matrix > 3 || (s.matrix >= 2 && s.bits != 8) || (s.matrix && s.rows % 16)) {
        throw std::runtime_error("mikiri: invalid packed tensor dimensions");
    }
    const size_t bytes = sizeof(s) + (s.rows + (s.matrix ? s.cols : 0)) * sizeof(float) +
                         (s.matrix >= 2 ? 0 : 2u << s.bits) + static_cast<size_t>(s.rows) * (s.cols / 8) * s.bits;
    if (s.matrix == 3) {
        const size_t raw = static_cast<size_t>(s.rows) * s.cols;
        if (t.nbytes >= bytes || t.nbytes < bytes - raw + std::max<size_t>(284, raw / 2)) {
            throw std::runtime_error("mikiri: invalid compressed tensor length");
        }
    } else if (bytes != t.nbytes) {
        throw std::runtime_error("mikiri: invalid packed tensor length");
    }
    return s;
}

inline size_t expanded_bytes(const TensorView& t) {
    if (t.dtype != DType::Packed) return t.nbytes;
    const auto s = compact_shape(t);
    const size_t count = static_cast<size_t>(s.rows) * s.cols;
    return s.matrix ? sizeof(float) * (16 + s.cols + s.rows) + count * (s.matrix >= 2 ? 1 : 2) : s.rows * sizeof(float) + count * sizeof(int16_t);
}

inline void decode_bytes(const uint8_t* src, const uint8_t* end, uint8_t* out, size_t size) {
    constexpr unsigned bits = 12;
    constexpr unsigned range = 1u << bits;
    uint16_t table[range];
    unsigned head = 0;
    for (unsigned length = 1; length <= bits; ++length) {
        head <<= 1;
        for (unsigned i = 0; i < 256; ++i) {
            if (src[i] != length) continue;
            if (head >= (1u << length)) throw std::runtime_error("mikiri: invalid weight code lengths");
            unsigned prefix = 0;
            for (unsigned j = 0; j < length; ++j) prefix = (prefix << 1) | ((head >> j) & 1u);
            ++head;
            for (unsigned j = prefix; j < range; j += 1u << length) {
                table[j] = static_cast<uint16_t>(i | (length << 8));
            }
        }
    }
    if (head != range) throw std::runtime_error("mikiri: incomplete weight code table");
    uint32_t limit[4], pos[4] = {};
    const uint8_t* lane[4];
    std::memcpy(limit, src + 256, sizeof(limit));
    src += 256 + sizeof(limit);
    for (int j = 0; j < 4; ++j) {
        const size_t bytes = (static_cast<size_t>(limit[j]) + 7) / 8 + 3;
        if (limit[j] < size / 4 || limit[j] > size / 4 * bits || bytes > static_cast<size_t>(end - src)) {
            throw std::runtime_error("mikiri: invalid compressed weight length");
        }
        lane[j] = src;
        src += bytes;
    }
    if (src != end) throw std::runtime_error("mikiri: unused compressed weights");
    for (size_t i = 0; i < size; i += 4) {
        for (int j = 0; j < 4; ++j) {
            if (pos[j] >= limit[j]) throw std::runtime_error("mikiri: truncated compressed weights");
            uint32_t word;
            std::memcpy(&word, lane[j] + (pos[j] >> 3), 4);
            const uint16_t e = table[(word >> (pos[j] & 7)) & (range - 1)];
            out[i+j] = static_cast<uint8_t>(e);
            pos[j] += e >> 8;
        }
    }
    for (int j = 0; j < 4; ++j) {
        if (pos[j] != limit[j]) throw std::runtime_error("mikiri: invalid compressed weight stream");
    }
}

inline void unpack_tensor(TensorView& t, uint8_t* dst) {
    const auto s = compact_shape(t);
    const size_t count = s.rows + (s.matrix ? s.cols : 0);
    const uint8_t* scales = t.data + sizeof(s);
    std::vector<float> scale(count);
    std::memcpy(scale.data(), scales, count * sizeof(float));
    for (float v : scale) {
        if (!(v > 0.0f) || v > 1.e12f) throw std::runtime_error("mikiri: invalid packed tensor scale");
    }
    const uint8_t* table = scales + count * sizeof(float);
    const uint8_t* src = table + (s.matrix >= 2 ? 0 : 2u << s.bits);
    const uint32_t mask = (1u << s.bits) - 1;
    float* out = reinterpret_cast<float*>(dst);
    auto* weights = reinterpret_cast<int16_t*>(out + (s.matrix ? 16 : 0) + count);
    uint32_t block = 16;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (s.rows % 64 == 0 && x86_level() == X86Level::avx512 &&
        __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw")) block = 64;
#endif
    uint64_t max_squares = 0;
    if (s.matrix >= 2) {
        auto* bytes = reinterpret_cast<uint8_t*>(weights);
        const size_t raw = static_cast<size_t>(s.rows) * s.cols;
        std::vector<uint8_t> decoded;
        if (s.matrix == 3) {
            if (block != 16) decoded.resize(raw);
            auto* data = block == 16 ? bytes : decoded.data();
            decode_bytes(src, t.data + t.nbytes, data, raw);
            src = data;
        }
        if (block == 16) {
            if (bytes != src) std::memcpy(bytes, src, raw);
        } else {
            for (size_t start = 0; start < s.rows; start += block) {
                for (size_t d = 0; d < s.cols; d += 2) {
                    for (size_t j = 0; j < block; j += 16) {
                        std::memcpy(bytes + (start*s.cols + d*block + j*2), src + (start+j)*s.cols + d*16, 32);
                    }
                }
            }
        }
    } else for (uint32_t i = 0; i < s.rows; ++i) {
        uint64_t squares = 0;
        uint32_t bits = 0;
        int avail = 0;
        const size_t base = static_cast<size_t>(i - i % block) * s.cols + (i % block) * 2;
        for (uint32_t j = 0; j < s.cols; ++j) {
            while (avail < static_cast<int>(s.bits)) {
                bits |= static_cast<uint32_t>(*src++) << avail;
                avail += 8;
            }
            int16_t v;
            std::memcpy(&v, table + (bits & mask) * 2, 2);
            bits >>= s.bits;
            avail -= s.bits;
            if (s.matrix) {
                weights[base + (j / 2) * block * 2 + j % 2] = v;
                squares += static_cast<uint64_t>(static_cast<int>(v) * v);
            } else {
                weights[static_cast<size_t>(i) * s.cols + j] = v;
            }
        }
        max_squares = std::max(max_squares, squares);
    }
    if (s.matrix) {
#if defined(MIKIRI_COMPACT_I8MM)
        out[4] = arm_i8mm() ? 8.0f : 0.0f;
        if (out[4] == 8.0f) {
            const size_t n = static_cast<size_t>(s.rows) * s.cols;
            if (s.matrix >= 2) arm_repack(reinterpret_cast<uint8_t*>(weights), n);
            else arm_repack(weights, n);
        }
#endif
        const double max_norm = std::sqrt(static_cast<double>(std::max<uint64_t>(1, max_squares)));
        const double limit = std::floor(2140000000.0 / max_norm) - (s.cols <= 1024 ? 32 : 64);
        out[0] = static_cast<float>(std::min(limit, 2097152.0));
        out[1] = static_cast<float>(block);
        out[2] = s.matrix >= 2 ? 2.0f : 1.0f;
        out[3] = std::all_of(scale.begin(), scale.begin() + s.cols, [](float v) { return v == 1.0f; }) ? 1.0f : 0.0f;
        if (s.matrix >= 2) out[0] = static_cast<float>(std::min(32760u, 2140000000u / (128u*s.cols)));
    }
    std::memcpy(out + (s.matrix ? 16 : 0), scale.data(), count * sizeof(float));
    t.nbytes = expanded_bytes(t);
    t.dtype = s.matrix ? DType::Quantized : DType::Embedding;
    t.shape = {s.rows, s.cols};
    t.data = dst;
}

inline void unpack_tensors(std::unordered_map<std::string, TensorView>& tensors,
                           std::vector<uint8_t>& storage, size_t payload) {
    size_t used = 0;
    size_t total = 63;
    for (const auto& entry : tensors) {
        const TensorView& t = entry.second;
        if (t.nbytes > payload - used) throw std::runtime_error("mikiri: invalid packed tensor directory");
        used += t.nbytes;
        const size_t bytes = expanded_bytes(t);
        if (std::numeric_limits<size_t>::max() - total < 63 ||
            bytes > std::numeric_limits<size_t>::max() - total - 63) {
            throw std::runtime_error("mikiri: packed model too large");
        }
        total += (bytes + 63) & ~size_t(63);
    }
    storage.resize(total);
    size_t pos = (0u - reinterpret_cast<uintptr_t>(storage.data())) & 63;
    for (auto& entry : tensors) {
        TensorView& t = entry.second;
        uint8_t* dst = storage.data() + pos;
        if (t.dtype == DType::Packed) {
            unpack_tensor(t, dst);
        } else {
            std::memcpy(dst, t.data, t.nbytes);
            t.data = dst;
        }
        pos += (t.nbytes + 63) & ~size_t(63);
    }
}

}
