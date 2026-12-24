#include "simd_update.h"

#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(__i386__)
#  include <immintrin.h>
#endif

namespace base {
namespace {

void AdamWRowUpdateFallback(
    const float* grads,
    float* param,
    float* first,
    float* second,
    int64_t dim,
    const AdamWRowParams& q) {
  for (int64_t col = 0; col < dim; ++col) {
    const float grad  = grads[col];
    first[col]        = q.beta1 * first[col] + q.one_minus_beta1 * grad;
    second[col]       = q.beta2 * second[col] + q.one_minus_beta2 * grad * grad;
    const float m_hat = first[col] * q.correction1;
    const float v_hat = second[col] * q.correction2;
    param[col]        = q.decay * param[col] -
                 q.learning_rate * m_hat / (std::sqrt(v_hat) + q.epsilon);
  }
}

#if defined(__x86_64__) || defined(__i386__)
__attribute__((target("avx2,fma"), noinline)) void AdamWRowUpdateAvx2(
    const float* grads,
    float* param,
    float* first,
    float* second,
    int64_t dim,
    const AdamWRowParams& q) {
  const __m256 vbeta1       = _mm256_set1_ps(q.beta1);
  const __m256 vone_minus_1 = _mm256_set1_ps(q.one_minus_beta1);
  const __m256 vbeta2       = _mm256_set1_ps(q.beta2);
  const __m256 vone_minus_2 = _mm256_set1_ps(q.one_minus_beta2);
  const __m256 vcorr1       = _mm256_set1_ps(q.correction1);
  const __m256 vcorr2       = _mm256_set1_ps(q.correction2);
  const __m256 vdecay       = _mm256_set1_ps(q.decay);
  const __m256 vlr          = _mm256_set1_ps(q.learning_rate);
  const __m256 veps         = _mm256_set1_ps(q.epsilon);

  int64_t col = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 grad = _mm256_loadu_ps(grads + col);
    const __m256 p    = _mm256_loadu_ps(param + col);
    __m256 m1         = _mm256_loadu_ps(first + col);
    __m256 m2         = _mm256_loadu_ps(second + col);
    m1 = _mm256_fmadd_ps(vbeta1, m1, _mm256_mul_ps(vone_minus_1, grad));
    m2 = _mm256_fmadd_ps(
        vbeta2, m2, _mm256_mul_ps(vone_minus_2, _mm256_mul_ps(grad, grad)));
    const __m256 m_hat   = _mm256_mul_ps(m1, vcorr1);
    const __m256 v_hat   = _mm256_mul_ps(m2, vcorr2);
    const __m256 denom   = _mm256_add_ps(_mm256_sqrt_ps(v_hat), veps);
    const __m256 updated = _mm256_fmsub_ps(
        vdecay, p, _mm256_div_ps(_mm256_mul_ps(vlr, m_hat), denom));
    _mm256_storeu_ps(first + col, m1);
    _mm256_storeu_ps(second + col, m2);
    _mm256_storeu_ps(param + col, updated);
  }
  for (; col < dim; ++col) {
    const float grad  = grads[col];
    first[col]        = q.beta1 * first[col] + q.one_minus_beta1 * grad;
    second[col]       = q.beta2 * second[col] + q.one_minus_beta2 * grad * grad;
    const float m_hat = first[col] * q.correction1;
    const float v_hat = second[col] * q.correction2;
    param[col]        = q.decay * param[col] -
                 q.learning_rate * m_hat / (std::sqrt(v_hat) + q.epsilon);
  }
}

__attribute__((target("avx2,fma"))) inline float HorizontalSum256(__m256 v) {
  __m128 sum =
      _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
  sum = _mm_add_ps(sum, _mm_movehdup_ps(sum));
  sum = _mm_add_ss(sum, _mm_movehl_ps(sum, sum));
  return _mm_cvtss_f32(sum);
}

__attribute__((target("avx2,fma"), noinline)) void SgdSubtractRowAvx2Impl(
    float* value, const float* grad, int64_t dim, float learning_rate) {
  const __m256 vlr = _mm256_set1_ps(learning_rate);
  int64_t col      = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 g = _mm256_loadu_ps(grad + col);
    const __m256 v = _mm256_loadu_ps(value + col);
    _mm256_storeu_ps(value + col, _mm256_fnmadd_ps(vlr, g, v));
  }
  for (; col < dim; ++col)
    value[col] -= learning_rate * grad[col];
}

__attribute__((target("avx2,fma"), noinline)) void AdaGradRowUpdateAvx2Impl(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  const __m256 vlr  = _mm256_set1_ps(learning_rate);
  const __m256 veps = _mm256_set1_ps(epsilon);
  int64_t col       = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 g = _mm256_loadu_ps(grad + col);
    __m256 a       = _mm256_loadu_ps(accum + col);
    __m256 p       = _mm256_loadu_ps(param + col);
    a              = _mm256_fmadd_ps(g, g, a);
    const __m256 adaptive_lr =
        _mm256_div_ps(vlr, _mm256_add_ps(_mm256_sqrt_ps(a), veps));
    p = _mm256_fnmadd_ps(adaptive_lr, g, p);
    _mm256_storeu_ps(accum + col, a);
    _mm256_storeu_ps(param + col, p);
  }
  for (; col < dim; ++col) {
    accum[col] += grad[col] * grad[col];
    const float adaptive_lr = learning_rate / (std::sqrt(accum[col]) + epsilon);
    param[col] -= adaptive_lr * grad[col];
  }
}

__attribute__((target("avx2,fma"), noinline)) void
RowWiseAdaGradRowUpdateAvx2Impl(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  const __m256 vlr = _mm256_set1_ps(learning_rate);
  __m256 sum       = _mm256_setzero_ps();
  int64_t col      = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 g = _mm256_loadu_ps(grad + col);
    sum            = _mm256_fmadd_ps(g, g, sum);
  }
  float grad_square_mean = HorizontalSum256(sum);
  for (; col < dim; ++col)
    grad_square_mean += grad[col] * grad[col];
  grad_square_mean /= static_cast<float>(dim);
  *accum += grad_square_mean;
  const float adaptive_lr = learning_rate / (std::sqrt(*accum) + epsilon);

  col = 0;
  for (; col + 8 <= dim; col += 8) {
    const __m256 g = _mm256_loadu_ps(grad + col);
    const __m256 p = _mm256_loadu_ps(param + col);
    _mm256_storeu_ps(
        param + col, _mm256_fnmadd_ps(_mm256_set1_ps(adaptive_lr), g, p));
  }
  for (; col < dim; ++col)
    param[col] -= adaptive_lr * grad[col];
}
#endif

void SgdSubtractRowFallback(
    float* value, const float* grad, int64_t dim, float learning_rate) {
  for (int64_t col = 0; col < dim; ++col)
    value[col] -= learning_rate * grad[col];
}

void AdaGradRowUpdateFallback(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  for (int64_t col = 0; col < dim; ++col) {
    accum[col] += grad[col] * grad[col];
    const float adaptive_lr = learning_rate / (std::sqrt(accum[col]) + epsilon);
    param[col] -= adaptive_lr * grad[col];
  }
}

void RowWiseAdaGradRowUpdateFallback(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  float grad_square_mean = 0.0f;
  for (int64_t col = 0; col < dim; ++col)
    grad_square_mean += grad[col] * grad[col];
  grad_square_mean /= static_cast<float>(dim);
  *accum += grad_square_mean;
  const float adaptive_lr = learning_rate / (std::sqrt(*accum) + epsilon);
  for (int64_t col = 0; col < dim; ++col)
    param[col] -= adaptive_lr * grad[col];
}

} // namespace

bool SimdUpdateAvx2Enabled() {
#if defined(__x86_64__) || defined(__i386__)
  static const bool enabled = [] {
    const char* disable = std::getenv("RECSTORE_OPTIMIZER_AVX2");
    if (disable != nullptr && std::strcmp(disable, "0") == 0)
      return false;
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  }();
  return enabled;
#else
  return false;
#endif
}

AdamWRowUpdateFn SelectAdamWRowUpdate() {
#if defined(__x86_64__) || defined(__i386__)
  return SimdUpdateAvx2Enabled()
           ? &AdamWRowUpdateAvx2
           : &AdamWRowUpdateFallback;
#else
  return &AdamWRowUpdateFallback;
#endif
}

SgdRowUpdateFn SelectSgdRowUpdate() {
#if defined(__x86_64__) || defined(__i386__)
  return SimdUpdateAvx2Enabled()
           ? &SgdSubtractRowAvx2Impl
           : &SgdSubtractRowFallback;
#else
  return &SgdSubtractRowFallback;
#endif
}

AdaGradRowUpdateFn SelectAdaGradRowUpdate() {
#if defined(__x86_64__) || defined(__i386__)
  return SimdUpdateAvx2Enabled()
           ? &AdaGradRowUpdateAvx2Impl
           : &AdaGradRowUpdateFallback;
#else
  return &AdaGradRowUpdateFallback;
#endif
}

AdaGradRowUpdateFn SelectRowWiseAdaGradRowUpdate() {
#if defined(__x86_64__) || defined(__i386__)
  return SimdUpdateAvx2Enabled()
           ? &RowWiseAdaGradRowUpdateAvx2Impl
           : &RowWiseAdaGradRowUpdateFallback;
#else
  return &RowWiseAdaGradRowUpdateFallback;
#endif
}

void SgdSubtractRowScalar(
    float* value, const float* grad, int64_t dim, float learning_rate) {
  SgdSubtractRowFallback(value, grad, dim, learning_rate);
}

void SgdSubtractRowAvx2(
    float* value, const float* grad, int64_t dim, float learning_rate) {
#if defined(__x86_64__) || defined(__i386__)
  SgdSubtractRowAvx2Impl(value, grad, dim, learning_rate);
#else
  SgdSubtractRowFallback(value, grad, dim, learning_rate);
#endif
}

void AdaGradRowUpdateScalar(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  AdaGradRowUpdateFallback(grad, param, accum, dim, learning_rate, epsilon);
}

void AdaGradRowUpdateAvx2(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
#if defined(__x86_64__) || defined(__i386__)
  AdaGradRowUpdateAvx2Impl(grad, param, accum, dim, learning_rate, epsilon);
#else
  AdaGradRowUpdateFallback(grad, param, accum, dim, learning_rate, epsilon);
#endif
}

void RowWiseAdaGradRowUpdateScalar(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
  RowWiseAdaGradRowUpdateFallback(
      grad, param, accum, dim, learning_rate, epsilon);
}

void RowWiseAdaGradRowUpdateAvx2(
    const float* grad,
    float* param,
    float* accum,
    int64_t dim,
    float learning_rate,
    float epsilon) {
#if defined(__x86_64__) || defined(__i386__)
  RowWiseAdaGradRowUpdateAvx2Impl(
      grad, param, accum, dim, learning_rate, epsilon);
#else
  RowWiseAdaGradRowUpdateFallback(
      grad, param, accum, dim, learning_rate, epsilon);
#endif
}

} // namespace base
