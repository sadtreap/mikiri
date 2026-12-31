#include "mikiri/core/gemm.hpp"

#include "mikiri/core/x86.hpp"

namespace mikiri {

using Kernel = decltype(detail::project);
Kernel linear_f32_baseline;
Kernel linear_f32_avx2;
Kernel linear_f32_avx512;

static Kernel* select_kernel() {
    const auto level = detail::x86_level();
    if (level == detail::X86Level::avx512) return linear_f32_avx512;
    if (level == detail::X86Level::avx2) return linear_f32_avx2;
    return linear_f32_baseline;
}

void detail::project(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c,
    int32_t first_weight, float* relu_scratch, float rms_eps
) {
    static const auto kernel = select_kernel();
    kernel(M, N, K, A, B, bias, C, add_to_c, first_weight, relu_scratch, rms_eps);
}

void detail::linear(
    int32_t M, int32_t N, int32_t K, const float* A, const TensorView& B, const float* bias,
    float* C, bool add_to_c, int32_t first_weight, float* relu_scratch
) {
    detail::project(M, N, K, A, B, bias, C, add_to_c, first_weight, relu_scratch, 0.0f);
}

void linear_f32(
    int32_t M, int32_t N, int32_t K,
    const float* A, const TensorView& B, const float* bias, float* C, bool add_to_c
) {
    detail::linear(M, N, K, A, B, bias, C, add_to_c);
}

}  // namespace mikiri
