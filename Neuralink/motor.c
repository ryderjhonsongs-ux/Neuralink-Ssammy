#include <math.h>
#include <stddef.h>

#if defined(__GNUC__) || defined(__clang__)
#define LIKELY(x)   __builtin_expect(!!(x), 1)
#define UNLIKELY(x) __builtin_expect(!!(x), 0)
#define RESTRICT    __restrict__
#else
#define LIKELY(x)   (x)
#define UNLIKELY(x) (x)
#define RESTRICT    restrict
#endif

// Función estática para el cálculo
static inline double clamp_exp_arg(double v) {
    if (UNLIKELY(v < -500.0)) return -500.0;
    if (UNLIKELY(v > 500.0))  return 500.0;
    return v;
}

// Implementación base de la derivada de ReLU
static void d_relu_c_impl(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        y[i] = LIKELY(x[i] > 0.0) ? 1.0 : 0.0;
    }
}

void c_sig(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        double v = clamp_exp_arg(x[i]);
        y[i] = 1.0 / (1.0 + exp(-v));
    }
}

void c_d_sig(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        double v = clamp_exp_arg(x[i]);
        double s = 1.0 / (1.0 + exp(-v));
        y[i] = s * (1.0 - s);
    }
}

void c_tanh(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        y[i] = tanh(x[i]);
    }
}

void c_d_tanh(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        double t = tanh(x[i]);
        y[i] = 1.0 - (t * t);
    }
}

void c_relu(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    #pragma omp simd
    for (size_t i = 0; i < n; ++i) {
        double v = x[i];
        y[i] = LIKELY(v > 0.0) ? v : 0.0;
    }
}

void c_d_relu(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    d_relu_c_impl(x, y, n);
}

void asm_d_relu(const double * RESTRICT x, double * RESTRICT y, size_t n) {
    d_relu_c_impl(x, y, n);
}

const char *motor_asm_backend(void) {
    return "c_pure_vectorized"; // Cambié el nombre para que sepas que ahora está vectorizado
}
