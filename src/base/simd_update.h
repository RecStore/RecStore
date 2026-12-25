#pragma once

#include <cstdint>

namespace base {

struct AdamWRowParams {
  float beta1;
  float one_minus_beta1;
  float beta2;
  float one_minus_beta2;
  float correction1;
  float correction2;
  float decay;
  float learning_rate;
  float epsilon;
};

using AdamWRowUpdateFn = void (*)(
    const float*, float*, float*, float*, int64_t, const AdamWRowParams&);

// Runtime-selected SIMD row kernels shared by the optimizer fallback paths
// and the composite engine's in-place flat updates. The AVX2+FMA kernels are
// compiled with per-function target attributes, so the binaries stay portable
// on CPUs without AVX2/FMA. RECSTORE_OPTIMIZER_AVX2=0 forces the scalar paths.
bool SimdUpdateAvx2Enabled();

AdamWRowUpdateFn SelectAdamWRowUpdate();

using SgdRowUpdateFn = void (*)(float*, const float*, int64_t, float);
SgdRowUpdateFn SelectSgdRowUpdate();

using AdaGradRowUpdateFn =
    void (*)(const float*, float*, float*, int64_t, float, float);
AdaGradRowUpdateFn SelectAdaGradRowUpdate();
AdaGradRowUpdateFn SelectRowWiseAdaGradRowUpdate();

void SgdSubtractRowScalar(
    float* value, const float* grad, int64_t dim, float learning_rate);
void SgdSubtractRowAvx2(
    float* value, const float* grad, int64_t dim, float learning_rate);

void AdaGradRowUpdateScalar(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon);
void AdaGradRowUpdateAvx2(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon);

void RowWiseAdaGradRowUpdateScalar(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon);
void RowWiseAdaGradRowUpdateAvx2(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon);

} // namespace base
