#if defined(__GNUC__) || defined(__clang__)

#define MIKIRI_FAST __attribute__((target("avx2,fma")))

MIKIRI_FAST void compact_gain64(float* dst, const float* gain, float eps) {
    __m256 x[8];
    for (int i = 0; i < 8; ++i) x[i] = _mm256_loadu_ps(dst + 8*i);
    __m256 sums[4];
    for (int i = 0; i < 4; ++i) sums[i] = _mm256_fmadd_ps(x[i], x[i], _mm256_mul_ps(x[4+i], x[4+i]));
    const auto sum = _mm256_add_ps(_mm256_add_ps(sums[0], sums[1]), _mm256_add_ps(sums[2], sums[3]));
    auto s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    const float norm = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55))) * (1.0f/64);
    const auto f = _mm256_set1_ps(1.0f / std::sqrt(norm + eps));
    for (int i = 0; i < 8; ++i) {
        const auto v = _mm256_mul_ps(x[i], f);
        _mm256_storeu_ps(dst + 8*i, _mm256_mul_ps(v, _mm256_loadu_ps(gain + 8*i)));
    }
}

MIKIRI_FAST inline float compact_softmax(float* scores, int count) {
    const int length = (count + 7) & -8;
    for (int j = count; j < length; ++j) scores[j] = -1.e30f;
    __m256 mx = _mm256_loadu_ps(scores);
    for (int j = 8; j < length; j += 8) mx = _mm256_max_ps(mx, _mm256_loadu_ps(scores + j));
    mx = _mm256_max_ps(mx, _mm256_permute2f128_ps(mx, mx, 1));
    mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, 0x4e));
    mx = _mm256_max_ps(mx, _mm256_permute_ps(mx, 0xb1));
    __m256 sum = _mm256_setzero_ps();
    for (int j = 0; j < length; j += 8) {
        const __m256 x = _mm256_max_ps(_mm256_set1_ps(-87.f), _mm256_sub_ps(_mm256_loadu_ps(scores + j), mx));
        const __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.442695040889f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), x);
        r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.428606765330187e-6f), r);
        __m256 p = _mm256_set1_ps(1.0f / 5040);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
        const auto exponent = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
        const __m256 e = _mm256_mul_ps(p, _mm256_castsi256_ps(exponent));
        _mm256_storeu_ps(scores + j, e);
        sum = _mm256_add_ps(sum, e);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return 1.0f / _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
}

MIKIRI_FAST inline __m128 compact_reduce(const __m256* a) {
    __m128 q[4];
    for (int j = 0; j < 4; ++j) q[j] = _mm_add_ps(_mm256_castps256_ps128(a[j]), _mm256_extractf128_ps(a[j], 1));
    const __m128 x = _mm_add_ps(_mm_shuffle_ps(q[0], q[1], 0x44), _mm_shuffle_ps(q[0], q[1], 0xee));
    const __m128 y = _mm_add_ps(_mm_shuffle_ps(q[2], q[3], 0x44), _mm_shuffle_ps(q[2], q[3], 0xee));
    return _mm_add_ps(_mm_shuffle_ps(x, y, 0x88), _mm_shuffle_ps(x, y, 0xdd));
}

#define MIKIRI_WIDE __attribute__((target("avx512f,avx2,fma")))

MIKIRI_WIDE inline __m512 compact_unpack16(const uint8_t* ptr) {
    const auto u = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u), 16));
}

template<int R>
MIKIRI_WIDE void compact_stream_full(const HistoryView& h, const float* q, float* out, float* decoder) {
    constexpr int M = R == 3 ? 4 : 2;
    constexpr int D = 4;
    const int previous = h.count - 1;
    alignas(64) float weights[R][128];
    const float* query[R];
    for (int i = 0; i < R; ++i) query[i] = i < 3 ? q + i*64 : decoder + (i-3)*64;
    for (int j = 0; j < h.count; j += 4) {
        const uint8_t* ptrs[4];
        for (int t = 0; t < 4; ++t) ptrs[t] = j+t < previous ? h.keys + (j+t)*128 : h.current_k;
        __m256 half[R][4];
        for (int k = 0; k < 4; k += M) {
            __m512 accum[R][M] = {};
            for (int d = 0; d < 64; d += 16) {
                __m512 rows[M];
                for (int t = 0; t < M; ++t) rows[t] = compact_unpack16(ptrs[k+t] + d*2);
                for (int i = 0; i < R; ++i) {
                    const __m512 a = _mm512_loadu_ps(query[i] + d);
                    for (int t = 0; t < M; ++t) accum[i][t] = _mm512_fmadd_ps(a, rows[t], accum[i][t]);
                }
            }
            for (int i = 0; i < R; ++i) {
                for (int t = 0; t < M; ++t) {
                    const auto a = accum[i][t];
                    const auto hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
                    half[i][k+t] = _mm256_add_ps(_mm512_castps512_ps256(a), hi);
                }
            }
        }
        for (int i = 0; i < R; ++i) _mm_store_ps(weights[i]+j, _mm_mul_ps(compact_reduce(half[i]), _mm_set1_ps(0.125f)));
    }
    float norm[R];
    for (int i = 0; i < R; ++i) norm[i] = compact_softmax(weights[i], h.count);
    for (int k = 0; k < 4; k += D) {
        __m512 sum[R][D] = {};
        for (int j = 0; j < previous; ++j) {
            __m512 vals[D];
            for (int t = 0; t < D; ++t) vals[t] = compact_unpack16(h.values + j*128 + (k+t)*32);
            for (int i = 0; i < R; ++i) {
                auto z = _mm512_set1_ps(weights[i][j]);
                for (int t = 0; t < D; ++t) sum[i][t] = _mm512_fmadd_ps(z, vals[t], sum[i][t]);
            }
        }
        for (int i = 0; i < R; ++i) {
            float* y = i < 3 ? out + i*64 : decoder + (i-3)*64;
            const auto last = _mm512_set1_ps(weights[i][previous]);
            const auto inverse = _mm512_set1_ps(norm[i]);
            for (int t = 0; t < D; ++t) {
                const auto val = _mm512_fmadd_ps(last, _mm512_loadu_ps(h.current_v + (k+t)*16), sum[i][t]);
                _mm512_storeu_ps(y + (k+t)*16, _mm512_mul_ps(inverse, val));
            }
        }
    }
}

template<int R, int V>
MIKIRI_WIDE void compact_tiles_wide(int rows, const float* q, int q_stride, const float* keys, size_t pitch,
                                   const float* values, int v_stride, int count, float* out, int out_stride, float* decoder = nullptr) {
    for (int base = 0; base < rows; base += R) {
        const int active = std::min(R, rows - base);
        const float* query[R];
        for (int i = 0; i < R; ++i) {
            query[i] = R == 6 && i >= 3 ? decoder + (i-3)*64
                                        : q + static_cast<size_t>(base + std::min(active-1, i)) * q_stride;
        }
        alignas(64) float scores[R][128];
        for (int j = 0;; j = std::min(j+V*16, count-V*16)) {
            __m512 acc[R][V] = {};
            for (int k = 0; k < 64; ++k) {
                const auto* p = keys + k*pitch + j;
                __m512 v[V];
                for (int t = 0; t < V-1; ++t) v[t] = _mm512_loadu_ps(p + t*16);
                const auto mask = static_cast<__mmask16>(0xffffu >> std::max(0, V*16 - count));
                v[V-1] = _mm512_maskz_loadu_ps(mask, p + (V-1)*16);
                for (int i = 0; i < R; ++i) {
                    const auto x = _mm512_set1_ps(query[i][k]);
                    for (int t = 0; t < V; ++t) acc[i][t] = _mm512_fmadd_ps(v[t], x, acc[i][t]);
                }
            }
            for (int i = 0; i < R; ++i) {
                for (int t = 0; t < V; ++t) {
                    _mm512_storeu_ps(scores[i]+j+t*16, _mm512_mul_ps(acc[i][t], _mm512_set1_ps(.125f)));
                }
            }
            if (j+V*16 >= count) break;
        }
        float norm[R];
        for (int i = 0; i < R; ++i) norm[i] = compact_softmax(scores[i], count);
        __m512 sum[R][4] = {};
        for (int j = 0; j < count; ++j) {
            __m512 coeff[R];
            for (int i = 0; i < R; ++i) coeff[i] = _mm512_set1_ps(scores[i][j]);
            for (int d = 0; d < 4; ++d) {
                const auto v = _mm512_loadu_ps(values + static_cast<size_t>(j) * v_stride + d*16);
                for (int i = 0; i < R; ++i) sum[i][d] = _mm512_fmadd_ps(v, coeff[i], sum[i][d]);
            }
        }
        for (int i = 0; i < active; ++i) {
            float* dst = R == 6 && i >= 3 ? decoder + (i-3)*64 : out + static_cast<size_t>(base+i) * out_stride;
            for (int d = 0; d < 4; ++d) _mm512_storeu_ps(dst + d*16, _mm512_mul_ps(sum[i][d], _mm512_set1_ps(norm[i])));
        }
    }
}

#undef MIKIRI_WIDE

MIKIRI_FAST inline __m256 compact_bf16(const uint8_t* p) {
    const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
}

MIKIRI_FAST void compact_stream(const HistoryView& h, const float* q, float* out) {
    alignas(64) float weights[3][128];
    const int previous = h.count - 1;
    for (int j = 0; j < h.count; j += 4) {
        const uint8_t* ptrs[4];
        for (int t = 0; t < 4; ++t) ptrs[t] = j+t < previous ? h.keys + (j+t)*128 : h.current_k;
        __m256 accum[3][4] = {};
        for (int d = 0; d < 64; d += 8) {
            for (int t = 0; t < 4; ++t) {
                const __m256 k = compact_bf16(ptrs[t] + d*2);
                for (int i = 0; i < 3; ++i) accum[i][t] = _mm256_fmadd_ps(_mm256_loadu_ps(q + i*64 + d), k, accum[i][t]);
            }
        }
        for (int i = 0; i < 3; ++i) _mm_store_ps(weights[i]+j, _mm_mul_ps(compact_reduce(accum[i]), _mm_set1_ps(0.125f)));
    }
    float norm[3];
    for (int i = 0; i < 3; ++i) norm[i] = compact_softmax(weights[i], h.count);
    for (int d = 0; d < 64; d += 16) {
        __m256 sum[3][2] = {};
        for (int j = 0; j < previous; ++j) {
            const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(h.values + j*128 + d*2));
            const auto a = _mm256_castsi256_ps(_mm256_unpacklo_epi16(_mm256_setzero_si256(), v));
            const auto b = _mm256_castsi256_ps(_mm256_unpackhi_epi16(_mm256_setzero_si256(), v));
            for (int i = 0; i < 3; ++i) {
                const auto test = _mm256_broadcast_ss(weights[i]+j);
                sum[i][0] = _mm256_fmadd_ps(a, test, sum[i][0]);
                sum[i][1] = _mm256_fmadd_ps(b, test, sum[i][1]);
            }
        }
        for (int i = 0; i < 3; ++i) {
            const __m256 last = _mm256_set1_ps(weights[i][previous]);
            const __m256 inverse = _mm256_set1_ps(norm[i]);
            const __m256 a = _mm256_permute2f128_ps(sum[i][0], sum[i][1], 0x20);
            const __m256 b = _mm256_permute2f128_ps(sum[i][0], sum[i][1], 0x31);
            _mm256_storeu_ps(out + i*64 + d, _mm256_mul_ps(inverse, _mm256_fmadd_ps(last, _mm256_loadu_ps(h.current_v + d), a)));
            _mm256_storeu_ps(out + i*64 + d+8, _mm256_mul_ps(inverse, _mm256_fmadd_ps(last, _mm256_loadu_ps(h.current_v + d+8), b)));
        }
    }
}

MIKIRI_FAST void compact_tiles(int rows, const float* q, int q_stride, const float* keys, size_t pitch,
                              const float* values, int v_stride, int count, float* out, int out_stride) {
    if (detail::x86_level() == detail::X86Level::avx512) {
        if (rows > 3 && count > 32 && count <= 48) return compact_tiles_wide<5, 3>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
        if (rows > 3 && count > 16) return compact_tiles_wide<5, 2>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
        if (rows > 3) return compact_tiles_wide<5, 1>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
        if (count > 48 && (count <= 64 || count > 96)) {
            return compact_tiles_wide<3, 4>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
        }
        if (count > 32) return compact_tiles_wide<3, 3>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
        return compact_tiles_wide<3, 2>(rows, q, q_stride, keys, pitch, values, v_stride, count, out, out_stride);
    }
    for (int base = 0; base < rows; base += 3) {
        const int active = std::min(3, rows - base);
        const float* query[3];
        for (int i = 0; i < 3; ++i) query[i] = q + static_cast<size_t>(base + std::min(active-1, i)) * q_stride;
        alignas(64) float scores[3][128];
        for (int j = 0;; j = std::min(j+16, count-16)) {
            __m256 acc[3][2] = {};
            for (int k = 0; k < 64; ++k) {
                const auto* p = keys + k*pitch + j;
                const auto a = _mm256_loadu_ps(p);
                const auto b = _mm256_loadu_ps(p + 8);
                for (int i = 0; i < 3; ++i) {
                    const auto x = _mm256_broadcast_ss(query[i]+k);
                    acc[i][0] = _mm256_fmadd_ps(a, x, acc[i][0]);
                    acc[i][1] = _mm256_fmadd_ps(b, x, acc[i][1]);
                }
            }
            for (int i = 0; i < 3; ++i) {
                _mm256_storeu_ps(scores[i]+j, _mm256_mul_ps(acc[i][0], _mm256_set1_ps(.125f)));
                _mm256_storeu_ps(scores[i]+j+8, _mm256_mul_ps(acc[i][1], _mm256_set1_ps(.125f)));
            }
            if (j+16 == count) break;
        }
        float norm[3];
        for (int i = 0; i < 3; ++i) norm[i] = compact_softmax(scores[i], count);
        for (int k = 0; k < 64; k += 32) {
            __m256 sum[3][4] = {};
            for (int j = 0; j < count; ++j) {
                __m256 coeff[3];
                for (int i = 0; i < 3; ++i) coeff[i] = _mm256_broadcast_ss(scores[i]+j);
                for (int d = 0; d < 4; ++d) {
                    const auto v = _mm256_loadu_ps(values + static_cast<size_t>(j) * v_stride + k + d*8);
                    for (int i = 0; i < 3; ++i) sum[i][d] = _mm256_fmadd_ps(v, coeff[i], sum[i][d]);
                }
            }
            for (int i = 0; i < active; ++i) {
                float* dst = out + static_cast<size_t>(base+i) * out_stride + k;
                for (int d = 0; d < 4; ++d) _mm256_storeu_ps(dst + d*8, _mm256_mul_ps(sum[i][d], _mm256_set1_ps(norm[i])));
            }
        }
    }
}

MIKIRI_FAST void embed256(const int16_t* data, const float* scale, const int16_t* ids,
                          int n, int dim, float* out) {
    for (int k = 0; k < dim; k += 64) {
        __m256 acc[8];
        for (int i = 0; i < 8; ++i) acc[i] = _mm256_loadu_ps(out + k + i*8);
        for (int j = 0; j < n; ++j) {
            const int id = ids[j];
            const auto s = _mm256_broadcast_ss(scale + id);
            const auto* a = data + static_cast<size_t>(id) * dim + k;
            for (int i = 0; i < 8; ++i) {
                const auto v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + i*8));
                const auto x = _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v));
                acc[i] = _mm256_fmadd_ps(x, s, acc[i]);
            }
        }
        for (int i = 0; i < 8; ++i) _mm256_storeu_ps(out + k + i*8, acc[i]);
    }
}

__attribute__((target("avx512f,fma")))
void embed512(const int16_t* data, const float* scale, const int16_t* ids,
              int n, int dim, float* out) {
    constexpr int V = 8;
    for (int k = 0; k < dim; k += V*16) {
        __m512 acc[V];
        for (int i = 0; i < V; ++i) acc[i] = _mm512_loadu_ps(out + k + i*16);
        for (int j = 0; j < n; ++j) {
            const int id = ids[j];
            const auto s = _mm512_set1_ps(scale[id]);
            const auto* a = data + static_cast<size_t>(id) * dim + k;
            for (int i = 0; i < V; ++i) {
                const auto v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i*16));
                const auto x = _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(v));
                acc[i] = _mm512_fmadd_ps(x, s, acc[i]);
            }
        }
        for (int i = 0; i < V; ++i) _mm512_storeu_ps(out + k + i*16, acc[i]);
    }
}

#undef MIKIRI_FAST
#endif
