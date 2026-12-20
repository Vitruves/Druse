/* ARM NEON SIMD-accelerated dense linear algebra, branchless Floyd-Warshall,
 * shifted power iteration, and shared thread-local heavy-atom graph/spectral
 * cache for cchem descriptor modules. */

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "fast_linalg.h"

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define HAVE_NEON 1
#else
#define HAVE_NEON 0
#endif

/* ============================================================================
 * Compact Exact Symmetric Householder + QL Eigensolver with Eigenvectors
 * Computes all eigenvalues (sorted ascending) and corresponding orthonormal
 * eigenvectors (columns of z[i * n + k]) for real symmetric n x n matrix z.
 * Uses ARM NEON dot/axpy inner loops on Householder updates.
 * ============================================================================ */

static inline double eigen_dot(const double* a, const double* b, int n) {
    int i = 0;
    double sum = 0.0;
#if HAVE_NEON && !defined(CCHEM_QSAR_ORIG_DISABLE_NEON)
    float64x2_t acc = vdupq_n_f64(0.0);
    for (; i + 1 < n; i += 2) {
        acc = vfmaq_f64(acc, vld1q_f64(a + i), vld1q_f64(b + i));
    }
    sum = vaddvq_f64(acc);
#endif
    for (; i < n; i++) sum += a[i] * b[i];
    return sum;
}

static inline void eigen_axpy(double alpha, const double* x, double* y, int n) {
    int i = 0;
#if HAVE_NEON && !defined(CCHEM_QSAR_ORIG_DISABLE_NEON)
    float64x2_t va = vdupq_n_f64(alpha);
    for (; i + 1 < n; i += 2) {
        float64x2_t vy = vld1q_f64(y + i);
        float64x2_t vx = vld1q_f64(x + i);
        vst1q_f64(y + i, vfmaq_f64(vy, va, vx));
    }
#endif
    for (; i < n; i++) y[i] += alpha * x[i];
}

bool fast_symmetric_eigenvectors(double* z, int n, double* d, double* e) {
    if (n <= 0) return false;
    if (n == 1) {
        d[0] = z[0];
        z[0] = 1.0;
        return true;
    }

    /* 1. Householder reduction to tridiagonal form (accumulating Q in z) */
    for (int i = n - 1; i >= 1; i--) {
        int l = i - 1;
        double h = 0.0, scale = 0.0;
        if (l > 0) {
            for (int k = 0; k <= l; k++) scale += fabs(z[i * n + k]);
            if (scale == 0.0) {
                e[i] = z[i * n + l];
            } else {
                double inv_s = 1.0 / scale;
                for (int k = 0; k <= l; k++) {
                    z[i * n + k] *= inv_s;
                    h += z[i * n + k] * z[i * n + k];
                }
                double f = z[i * n + l];
                double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
                e[i] = scale * g;
                h -= f * g;
                z[i * n + l] = f - g;
                f = 0.0;
                double inv_h = 1.0 / h;
                for (int j = 0; j <= l; j++) {
                    z[j * n + i] = z[i * n + j] * inv_h;
                    double gj = eigen_dot(&z[j * n], &z[i * n], j + 1);
                    for (int k = j + 1; k <= l; k++) gj += z[k * n + j] * z[i * n + k];
                    e[j] = gj * inv_h;
                    f += e[j] * z[i * n + j];
                }
                double hh = f / (h + h);
                for (int j = 0; j <= l; j++) {
                    double fj = z[i * n + j];
                    double gj = e[j] - hh * fj;
                    e[j] = gj;
                    eigen_axpy(-fj, e, &z[j * n], j + 1);
                    eigen_axpy(-gj, &z[i * n], &z[j * n], j + 1);
                }
            }
        } else {
            e[i] = z[i * n + l];
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    /* Accumulate orthogonal transformation matrix Q in z */
    for (int i = 0; i < n; i++) {
        int l = i - 1;
        if (d[i] != 0.0) {
            for (int j = 0; j <= l; j++) {
                double g = 0.0;
                for (int k = 0; k <= l; k++) g += z[i * n + k] * z[k * n + j];
                for (int k = 0; k <= l; k++) z[k * n + j] -= g * z[k * n + i];
            }
        }
        d[i] = z[i * n + i];
        z[i * n + i] = 1.0;
        for (int j = 0; j <= l; j++) {
            z[j * n + i] = 0.0;
            z[i * n + j] = 0.0;
        }
    }

    /* 2. Implicit QL iteration with shifts */
    for (int i = 1; i < n; i++) e[i - 1] = e[i];
    e[n - 1] = 0.0;

    for (int l = 0; l < n; l++) {
        int iter = 0;
        int m;
        do {
            for (m = l; m < n - 1; m++) {
                double dd = fabs(d[m]) + fabs(d[m + 1]);
                if (fabs(e[m]) + dd == dd) break;
            }
            if (m != l) {
                if (++iter > 60) return false;
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
                double s = 1.0, c = 1.0, p = 0.0;
                int i;
                for (i = m - 1; i >= l; i--) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r = hypot(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m] = 0.0;
                        break;
                    }
                    s = f / r;
                    c = g / r;
                    g = d[i + 1] - p;
                    r = (d[i] - g) * s + 2.0 * c * b;
                    p = s * r;
                    d[i + 1] = g + p;
                    g = c * r - b;
                    for (int k = 0; k < n; k++) {
                        double zk1 = z[k * n + i + 1];
                        double zk0 = z[k * n + i];
                        z[k * n + i + 1] = s * zk0 + c * zk1;
                        z[k * n + i]     = c * zk0 - s * zk1;
                    }
                }
                if (r == 0.0 && i >= l) continue;
                d[l] -= p;
                e[l] = g;
                e[m] = 0.0;
            }
        } while (m != l);
    }

    /* 3. Sort eigenvalues ascending and reorder eigenvector columns */
    for (int i = 0; i < n - 1; i++) {
        int k_min = i;
        double p = d[i];
        for (int j = i + 1; j < n; j++) {
            if (d[j] < p) {
                k_min = j;
                p = d[j];
            }
        }
        if (k_min != i) {
            d[k_min] = d[i];
            d[i] = p;
            for (int r = 0; r < n; r++) {
                double tmp = z[r * n + i];
                z[r * n + i] = z[r * n + k_min];
                z[r * n + k_min] = tmp;
            }
        }
    }
    return true;
}

/* ============================================================================
 * SIMD-Accelerated Householder Tridiagonalization + QL Eigensolver
 * ============================================================================ */

static inline double fast_hypot(double a, double b) {
    double ma = fabs(a), mb = fabs(b);
    if (ma < mb) { double t = ma; ma = mb; mb = t; }
    if (ma == 0.0) return 0.0;
    double r = mb / ma;
    return ma * sqrt(1.0 + r * r);
}

static void fast_tridiagonalize(double* restrict a, int n,
                                double* restrict d, double* restrict e,
                                double* restrict w) {
    for (int k = 0; k < n; k++) {
        d[k] = a[(size_t)k * (size_t)n + (size_t)k];
        e[k] = 0.0;
        if (k + 1 == n) break;
        double* v = a + (size_t)k * (size_t)n;
        int first = k + 1;
        double norm2 = 0.0;
        int i = first + 1;
#if HAVE_NEON
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        for (; i + 3 < n; i += 4) {
            float64x2_t x0 = vld1q_f64(v + i);
            float64x2_t x1 = vld1q_f64(v + i + 2);
            acc0 = vfmaq_f64(acc0, x0, x0);
            acc1 = vfmaq_f64(acc1, x1, x1);
        }
        if (i + 1 < n) {
            float64x2_t x0 = vld1q_f64(v + i);
            acc0 = vfmaq_f64(acc0, x0, x0);
            i += 2;
        }
        norm2 = vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
        for (; i < n; i++) norm2 += v[i] * v[i];
        if (norm2 == 0.0) {
            e[k] = v[first];
            continue;
        }
        double norm = sqrt(norm2 + v[first] * v[first]);
        e[k] = -copysign(norm, v[first]);
        v[first] -= e[k];
        double beta = 1.0 / (norm * fabs(v[first]));

        memset(w + first, 0, (size_t)(n - first) * sizeof(double));
        double vw = 0.0;
        for (int r = first; r < n; r++) {
            const double* row = a + (size_t)r * (size_t)n;
            double vr = v[r];
            double t = w[r] + row[r] * vr;
            int j = r + 1;
#if HAVE_NEON
            float64x2_t vvr = vdupq_n_f64(vr);
            float64x2_t vt0 = vdupq_n_f64(0.0);
            float64x2_t vt1 = vdupq_n_f64(0.0);
            float64x2_t vt2 = vdupq_n_f64(0.0);
            float64x2_t vt3 = vdupq_n_f64(0.0);
            for (; j + 7 < n; j += 8) {
                float64x2_t a0 = vld1q_f64(row + j);
                float64x2_t a1 = vld1q_f64(row + j + 2);
                float64x2_t a2 = vld1q_f64(row + j + 4);
                float64x2_t a3 = vld1q_f64(row + j + 6);
                vt0 = vfmaq_f64(vt0, a0, vld1q_f64(v + j));
                vt1 = vfmaq_f64(vt1, a1, vld1q_f64(v + j + 2));
                vt2 = vfmaq_f64(vt2, a2, vld1q_f64(v + j + 4));
                vt3 = vfmaq_f64(vt3, a3, vld1q_f64(v + j + 6));
                vst1q_f64(w + j,     vfmaq_f64(vld1q_f64(w + j),     a0, vvr));
                vst1q_f64(w + j + 2, vfmaq_f64(vld1q_f64(w + j + 2), a1, vvr));
                vst1q_f64(w + j + 4, vfmaq_f64(vld1q_f64(w + j + 4), a2, vvr));
                vst1q_f64(w + j + 6, vfmaq_f64(vld1q_f64(w + j + 6), a3, vvr));
            }
            for (; j + 3 < n; j += 4) {
                float64x2_t a0 = vld1q_f64(row + j);
                float64x2_t a1 = vld1q_f64(row + j + 2);
                vt0 = vfmaq_f64(vt0, a0, vld1q_f64(v + j));
                vt1 = vfmaq_f64(vt1, a1, vld1q_f64(v + j + 2));
                vst1q_f64(w + j,     vfmaq_f64(vld1q_f64(w + j),     a0, vvr));
                vst1q_f64(w + j + 2, vfmaq_f64(vld1q_f64(w + j + 2), a1, vvr));
            }
            if (j + 1 < n) {
                float64x2_t a0 = vld1q_f64(row + j);
                vt0 = vfmaq_f64(vt0, a0, vld1q_f64(v + j));
                vst1q_f64(w + j, vfmaq_f64(vld1q_f64(w + j), a0, vvr));
                j += 2;
            }
            t += vaddvq_f64(vaddq_f64(vaddq_f64(vt0, vt1), vaddq_f64(vt2, vt3)));
#endif
            for (; j < n; j++) {
                double aij = row[j];
                t += aij * v[j];
                w[j] += aij * vr;
            }
            double wr = beta * t;
            w[r] = wr;
            vw += vr * wr;
        }

        double correction = 0.5 * beta * vw;
        int r = first;
#if HAVE_NEON
        float64x2_t vcorr = vdupq_n_f64(correction);
        for (; r + 3 < n; r += 4) {
            vst1q_f64(w + r,     vfmsq_f64(vld1q_f64(w + r),     vcorr, vld1q_f64(v + r)));
            vst1q_f64(w + r + 2, vfmsq_f64(vld1q_f64(w + r + 2), vcorr, vld1q_f64(v + r + 2)));
        }
        if (r + 1 < n) {
            vst1q_f64(w + r, vfmsq_f64(vld1q_f64(w + r), vcorr, vld1q_f64(v + r)));
            r += 2;
        }
#endif
        for (; r < n; r++) w[r] -= correction * v[r];

        /* 2-row-blocked upper-triangular symmetric rank-2 update:
         * loads v[j] and w[j] once for every 2 rows, halving L1 read pressure. */
        for (r = first; r + 1 < n; r += 2) {
            double* row0 = a + (size_t)r * (size_t)n;
            double* row1 = row0 + n;
            double vr0 = v[r],     wr0 = w[r];
            double vr1 = v[r + 1], wr1 = w[r + 1];
            row0[r] -= vr0 * wr0 + wr0 * vr0;
            int j = r + 1;
#if HAVE_NEON
            float64x2_t vvr0 = vdupq_n_f64(vr0), vwr0 = vdupq_n_f64(wr0);
            float64x2_t vvr1 = vdupq_n_f64(vr1), vwr1 = vdupq_n_f64(wr1);
            for (; j + 3 < n; j += 4) {
                float64x2_t wj0 = vld1q_f64(w + j);
                float64x2_t wj1 = vld1q_f64(w + j + 2);
                float64x2_t vj0 = vld1q_f64(v + j);
                float64x2_t vj1 = vld1q_f64(v + j + 2);
                float64x2_t a00 = vfmsq_f64(vfmsq_f64(vld1q_f64(row0 + j),     vvr0, wj0), vwr0, vj0);
                float64x2_t a01 = vfmsq_f64(vfmsq_f64(vld1q_f64(row0 + j + 2), vvr0, wj1), vwr0, vj1);
                float64x2_t a10 = vfmsq_f64(vfmsq_f64(vld1q_f64(row1 + j),     vvr1, wj0), vwr1, vj0);
                float64x2_t a11 = vfmsq_f64(vfmsq_f64(vld1q_f64(row1 + j + 2), vvr1, wj1), vwr1, vj1);
                vst1q_f64(row0 + j,     a00);
                vst1q_f64(row0 + j + 2, a01);
                vst1q_f64(row1 + j,     a10);
                vst1q_f64(row1 + j + 2, a11);
            }
            if (j + 1 < n) {
                float64x2_t wj0 = vld1q_f64(w + j);
                float64x2_t vj0 = vld1q_f64(v + j);
                vst1q_f64(row0 + j, vfmsq_f64(vfmsq_f64(vld1q_f64(row0 + j), vvr0, wj0), vwr0, vj0));
                vst1q_f64(row1 + j, vfmsq_f64(vfmsq_f64(vld1q_f64(row1 + j), vvr1, wj0), vwr1, vj0));
                j += 2;
            }
#endif
            for (; j < n; j++) {
                double wj = w[j], vj = v[j];
                row0[j] -= vr0 * wj + wr0 * vj;
                row1[j] -= vr1 * wj + wr1 * vj;
            }
        }
        if (r < n) {
            double* row = a + (size_t)r * (size_t)n;
            row[r] -= 2.0 * v[r] * w[r];
        }
    }
}

static int cmp_double_asc(const void* lhs, const void* rhs) {
    double a = *(const double*)lhs;
    double b = *(const double*)rhs;
    return (a > b) - (a < b);
}

static void sort_doubles_asc(double* d, int n) {
    if (n <= 48) {
        for (int i = 1; i < n; i++) {
            double x = d[i];
            int j = i - 1;
            while (j >= 0 && d[j] > x) {
                d[j + 1] = d[j];
                j--;
            }
            d[j + 1] = x;
        }
    } else {
        qsort(d, (size_t)n, sizeof(double), cmp_double_asc);
    }
}

/* Classical implicit-shift QL fallback (guaranteed convergence on edge cases). */
static cchem_status_t tridiag_ql_fallback(double* d, double* e, int n) {
    for (int l = 0; l < n; l++) {
        for (int iter = 0; ; iter++) {
            int m = l;
            while (m + 1 < n && fabs(e[m]) > DBL_EPSILON * (fabs(d[m]) + fabs(d[m + 1]))) m++;
            if (m == l) break;
            if (iter == 64) return CCHEM_ERROR_INVALID_INPUT;
            double t = 0.5 * (d[l + 1] - d[l]);
            double shift = e[l] * (e[l] / (t + copysign(fast_hypot(t, e[l]), t)));
            double g = d[m] - d[l] + shift;
            double s = 1.0, c = 1.0, delta = 0.0;
            int i;
            for (i = m - 1; i >= l; i--) {
                double f = s * e[i];
                double b = c * e[i];
                double r = e[i + 1] = fast_hypot(f, g);
                if (r == 0.0) {
                    d[i + 1] -= delta;
                    e[m] = 0.0;
                    break;
                }
                double inv_r = 1.0 / r;
                s = f * inv_r;
                c = g * inv_r;
                g = d[i + 1] - delta;
                double change = (d[i] - g) * s + 2.0 * c * b;
                delta = s * change;
                d[i + 1] = g + delta;
                g = c * change - b;
            }
            if (i < l) {
                d[l] -= delta;
                e[l] = g;
                e[m] = 0.0;
            }
        }
    }
    return CCHEM_OK;
}

/* LAPACK DSTERF: Pal-Walker-Kahan sqrt-free implicit QL/QR (~1.5x faster than
 * standard QL because all sqrt()/hypot() calls are removed from the inner loop). */
static cchem_status_t tridiag_dsterf(double* restrict d, double* restrict e, int n) {
    if (n <= 1) return CCHEM_OK;
    double e2_stack[128];
    double* e2 = (n <= 128) ? e2_stack : malloc((size_t)n * sizeof(double));
    if (!e2) return CCHEM_ERROR_MEMORY;

    /* Check scale to prevent e[i]^2 overflow/underflow */
    double anorm = 0.0;
    for (int i = 0; i < n; i++) {
        double ad = fabs(d[i]);
        if (ad > anorm) anorm = ad;
        if (i + 1 < n) {
            double ae = fabs(e[i]);
            if (ae > anorm) anorm = ae;
        }
    }
    if (anorm == 0.0) {
        if (e2 != e2_stack) free(e2);
        return CCHEM_OK;
    }
    if (!isfinite(anorm)) {
        if (e2 != e2_stack) free(e2);
        return CCHEM_ERROR_INVALID_INPUT;
    }

    bool scaled = (anorm > 1e100 || anorm < 1e-100);
    double inv_scale = scaled ? (1.0 / anorm) : 1.0;
    if (scaled) {
        for (int i = 0; i < n; i++) d[i] *= inv_scale;
        for (int i = 0; i < n - 1; i++) {
            double es = e[i] * inv_scale;
            e2[i] = es * es;
        }
    } else {
        for (int i = 0; i < n - 1; i++) e2[i] = e[i] * e[i];
    }
    e2[n - 1] = 0.0;

    const double eps2 = DBL_EPSILON * DBL_EPSILON;
    int l1 = 0;
    int maxit = 30 * n;
    int jtot = 0;
    bool ok = true;

    while (l1 < n) {
        int l = l1;
        int m = l;
        while (m < n - 1) {
            if (fabs(e2[m]) <= eps2 * fabs(d[m] * d[m + 1]) + DBL_MIN) {
                e2[m] = 0.0;
                break;
            }
            m++;
        }
        if (m == l) {
            l1 = m + 1;
            continue;
        }
        if (m == l + 1) {
            double tr = 0.5 * (d[l] + d[l + 1]);
            double df = 0.5 * (d[l] - d[l + 1]);
            double rad = sqrt(df * df + e2[l]);
            d[l] = tr - rad;
            d[l + 1] = tr + rad;
            e2[l] = 0.0;
            l1 = m + 1;
            continue;
        }
        if (++jtot > maxit) {
            ok = false;
            break;
        }
        if (fabs(d[m]) < fabs(d[l])) {
            for (int a = l, b = m; a < b; a++, b--) {
                double tmp = d[a]; d[a] = d[b]; d[b] = tmp;
            }
            for (int a = l, b = m - 1; a < b; a++, b--) {
                double tmp = e2[a]; e2[a] = e2[b]; e2[b] = tmp;
            }
        }
        double rte = sqrt(e2[l]);
        double sigma = (d[l + 1] - d[l]) / (2.0 * rte);
        double r = sqrt(sigma * sigma + 1.0);
        sigma = d[l] - rte / (sigma + copysign(r, sigma));

        double c = 1.0, s = 0.0;
        double gamma = d[m] - sigma;
        double p = gamma * gamma;

        for (int i = m - 1; i >= l; i--) {
            double bb = e2[i];
            double rr = p + bb;
            if (i != m - 1) e2[i + 1] = s * rr;
            double oldc = c;
            double inv_rr = 1.0 / rr;
            c = p * inv_rr;
            s = bb * inv_rr;
            double oldgam = gamma;
            double alpha = d[i];
            gamma = c * (alpha - sigma) - s * oldgam;
            d[i + 1] = oldgam + (alpha - gamma);
            p = (c != 0.0) ? (gamma * gamma) / c : oldc * bb;
        }
        e2[l] = s * p;
        d[l] = sigma + gamma;
    }

    if (scaled) {
        for (int i = 0; i < n; i++) d[i] *= anorm;
    }
    if (e2 != e2_stack) free(e2);
    if (!ok) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
    return CCHEM_OK;
}

cchem_status_t fast_symmetric_eigenvalues(double* a, int n, double* d) {
    if (!a || !d || n < 1 || n > MAX_SPECTRUM_ATOMS) return CCHEM_ERROR_INVALID_INPUT;
    if (n == 1) {
        d[0] = a[0];
        return CCHEM_OK;
    }
    if (n == 2) {
        double tr = 0.5 * (a[0] + a[3]);
        double df = 0.5 * (a[0] - a[3]);
        double rad = fast_hypot(df, a[1]);
        d[0] = tr - rad;
        d[1] = tr + rad;
        return CCHEM_OK;
    }

    double stack_buf[384];
    double* buf = (n <= 128) ? stack_buf : malloc((size_t)(3 * n) * sizeof(double));
    if (!buf) return CCHEM_ERROR_MEMORY;
    double* e = buf;
    double* w = buf + n;
    double* d_bak = buf + 2 * n;

    fast_tridiagonalize(a, n, d, e, w);
    memcpy(d_bak, d, (size_t)n * sizeof(double));

    cchem_status_t st = tridiag_dsterf(d, e, n);
    if (st != CCHEM_OK) {
        memcpy(d, d_bak, (size_t)n * sizeof(double));
        st = tridiag_ql_fallback(d, e, n);
    }

    if (buf != stack_buf) free(buf);
    if (st != CCHEM_OK) return st;
    sort_doubles_asc(d, n);
    return CCHEM_OK;
}

/* ============================================================================
 * 6-Way NEON Division-Free Sturm Bisection for Top-3 & Bottom-3 Eigenvalues
 * Computes [hi1, hi2, hi3, lo1, lo2, lo3] of a tridiagonal (d, e) in ~7 us on
 * n = 41 (vs ~53 us full QL) with < 2e-14 accuracy on all multiplicities.
 * ============================================================================ */

#if HAVE_NEON
/* Exact IEEE-754 power-of-2 reciprocal for Sturm polynomial rescaling:
 * maps sc in [2^e, 2^{e+1}) to 2^{-e} with ZERO divisions and ZERO mantissa rounding. */
static inline float64x2_t sturm_pow2_inv_f64(float64x2_t sc) {
    const uint64x2_t exp_mask  = vdupq_n_u64(0x7FF0000000000000ULL);
    const uint64x2_t exp_bias2 = vdupq_n_u64(0x7FE0000000000000ULL);
    const uint64x2_t zero_u    = vdupq_n_u64(0);
    uint64x2_t e  = vandq_u64(vreinterpretq_u64_f64(sc), exp_mask);
    uint64x2_t ok = vandq_u64(vcgtq_u64(e, zero_u), vcltq_u64(e, exp_bias2));
    float64x2_t inv = vreinterpretq_f64_u64(vsubq_u64(exp_bias2, e));
    return vbslq_f64(ok, inv, vdupq_n_f64(1.0));
}

static inline float32x4_t sturm_pow2_inv_f32(float32x4_t sc) {
    const uint32x4_t exp_mask  = vdupq_n_u32(0x7F800000u);
    const uint32x4_t exp_bias2 = vdupq_n_u32(0x7F000000u);
    const uint32x4_t zero_u    = vdupq_n_u32(0);
    uint32x4_t e  = vandq_u32(vreinterpretq_u32_f32(sc), exp_mask);
    uint32x4_t ok = vandq_u32(vcgtq_u32(e, zero_u), vcltq_u32(e, exp_bias2));
    float32x4_t inv = vreinterpretq_f32_u32(vsubq_u32(exp_bias2, e));
    return vbslq_f32(ok, inv, vdupq_n_f32(1.0f));
}

static inline void sturm_count_6_nodiv_neon(const double* restrict d,
                                            const double* restrict e2,
                                            int n,
                                            float64x2_t mu0, float64x2_t mu1, float64x2_t mu2,
                                            int cnt[6]) {
    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t one_f = vdupq_n_f64(1.0);
    const uint64x2_t one = vdupq_n_u64(1);
    const uint64x2_t sign_mask = vdupq_n_u64(0x8000000000000000ULL);
    uint64x2_t c0 = vdupq_n_u64(0), c1 = vdupq_n_u64(0), c2 = vdupq_n_u64(0);

    float64x2_t pm0 = one_f, pm1 = one_f, pm2 = one_f;
    float64x2_t d0 = vdupq_n_f64(d[0]);
    float64x2_t p0 = vsubq_f64(d0, mu0);
    float64x2_t p1 = vsubq_f64(d0, mu1);
    float64x2_t p2 = vsubq_f64(d0, mu2);

    c0 = vsubq_u64(c0, vcltq_f64(p0, zero));
    c1 = vsubq_u64(c1, vcltq_f64(p1, zero));
    c2 = vsubq_u64(c2, vcltq_f64(p2, zero));

    uint64x2_t s0 = vbslq_u64(vceqq_f64(p0, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p0));
    uint64x2_t s1 = vbslq_u64(vceqq_f64(p1, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p1));
    uint64x2_t s2 = vbslq_u64(vceqq_f64(p2, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p2));

    for (int i = 1; i < n; i++) {
        float64x2_t di = vdupq_n_f64(d[i]);
        float64x2_t ei = vdupq_n_f64(e2[i - 1]);
        float64x2_t np0 = vfmsq_f64(vmulq_f64(vsubq_f64(di, mu0), p0), ei, pm0);
        float64x2_t np1 = vfmsq_f64(vmulq_f64(vsubq_f64(di, mu1), p1), ei, pm1);
        float64x2_t np2 = vfmsq_f64(vmulq_f64(vsubq_f64(di, mu2), p2), ei, pm2);
        pm0 = p0; p0 = np0;
        pm1 = p1; p1 = np1;
        pm2 = p2; p2 = np2;

        /* 5-instruction exact sign-change counter (replaces 9-op version) */
        uint64x2_t ns0 = vbslq_u64(vceqq_f64(p0, zero), s0, vreinterpretq_u64_f64(p0));
        uint64x2_t ns1 = vbslq_u64(vceqq_f64(p1, zero), s1, vreinterpretq_u64_f64(p1));
        uint64x2_t ns2 = vbslq_u64(vceqq_f64(p2, zero), s2, vreinterpretq_u64_f64(p2));
        c0 = vsubq_u64(c0, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s0, ns0))));
        c1 = vsubq_u64(c1, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s1, ns1))));
        c2 = vsubq_u64(c2, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s2, ns2))));
        s0 = ns0;
        s1 = ns1;
        s2 = ns2;

        /* Because (d, e2) are normalized to [-1, 1], |p_i| <= 3^32 < 2e15 << 1e308;
         * exact power-of-2 bit rescaling every 32 steps needs zero divisions. */
        if ((i & 31) == 0) {
            float64x2_t inv0 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p0), vabsq_f64(pm0)));
            float64x2_t inv1 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p1), vabsq_f64(pm1)));
            float64x2_t inv2 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p2), vabsq_f64(pm2)));
            p0 = vmulq_f64(p0, inv0); pm0 = vmulq_f64(pm0, inv0);
            p1 = vmulq_f64(p1, inv1); pm1 = vmulq_f64(pm1, inv1);
            p2 = vmulq_f64(p2, inv2); pm2 = vmulq_f64(pm2, inv2);
        }
    }
    (void)one; (void)sign_mask;
    cnt[0] = (int)vgetq_lane_u64(c0, 0); cnt[1] = (int)vgetq_lane_u64(c0, 1);
    cnt[2] = (int)vgetq_lane_u64(c1, 0); cnt[3] = (int)vgetq_lane_u64(c1, 1);
    cnt[4] = (int)vgetq_lane_u64(c2, 0); cnt[5] = (int)vgetq_lane_u64(c2, 1);
}
#endif

#if HAVE_NEON
/* 4-wide float32x4_t division-free Sturm count: evaluates all 6 shifts in
 * just 2 NEON registers (~28 ns/iter on n=41) to warm-start f64 bisection. */
static inline void sturm_count_6_f32_neon(const float* restrict d,
                                          const float* restrict e2,
                                          int n,
                                          float32x4_t mu0, float32x4_t mu1,
                                          int cnt[6]) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one_f = vdupq_n_f32(1.0f);
    uint32x4_t c0 = vdupq_n_u32(0), c1 = vdupq_n_u32(0);

    float32x4_t pm0 = one_f, pm1 = one_f;
    float32x4_t d0 = vdupq_n_f32(d[0]);
    float32x4_t p0 = vsubq_f32(d0, mu0);
    float32x4_t p1 = vsubq_f32(d0, mu1);

    c0 = vsubq_u32(c0, vcltq_f32(p0, zero));
    c1 = vsubq_u32(c1, vcltq_f32(p1, zero));
    uint32x4_t s0 = vbslq_u32(vceqq_f32(p0, zero), vreinterpretq_u32_f32(one_f), vreinterpretq_u32_f32(p0));
    uint32x4_t s1 = vbslq_u32(vceqq_f32(p1, zero), vreinterpretq_u32_f32(one_f), vreinterpretq_u32_f32(p1));

    for (int i = 1; i < n; i++) {
        float32x4_t di = vdupq_n_f32(d[i]);
        float32x4_t ei = vdupq_n_f32(e2[i - 1]);
        float32x4_t np0 = vfmsq_f32(vmulq_f32(vsubq_f32(di, mu0), p0), ei, pm0);
        float32x4_t np1 = vfmsq_f32(vmulq_f32(vsubq_f32(di, mu1), p1), ei, pm1);
        pm0 = p0; p0 = np0;
        pm1 = p1; p1 = np1;

        uint32x4_t ns0 = vbslq_u32(vceqq_f32(p0, zero), s0, vreinterpretq_u32_f32(p0));
        uint32x4_t ns1 = vbslq_u32(vceqq_f32(p1, zero), s1, vreinterpretq_u32_f32(p1));
        c0 = vsubq_u32(c0, vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(s0, ns0))));
        c1 = vsubq_u32(c1, vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(s1, ns1))));
        s0 = ns0;
        s1 = ns1;

        if ((i & 15) == 0) {
            float32x4_t inv0 = sturm_pow2_inv_f32(vmaxq_f32(vabsq_f32(p0), vabsq_f32(pm0)));
            float32x4_t inv1 = sturm_pow2_inv_f32(vmaxq_f32(vabsq_f32(p1), vabsq_f32(pm1)));
            p0 = vmulq_f32(p0, inv0); pm0 = vmulq_f32(pm0, inv0);
            p1 = vmulq_f32(p1, inv1); pm1 = vmulq_f32(pm1, inv1);
        }
    }
    cnt[0] = (int)vgetq_lane_u32(c0, 0); cnt[1] = (int)vgetq_lane_u32(c0, 1);
    cnt[2] = (int)vgetq_lane_u32(c0, 2); cnt[3] = (int)vgetq_lane_u32(c0, 3);
    cnt[4] = (int)vgetq_lane_u32(c1, 0); cnt[5] = (int)vgetq_lane_u32(c1, 1);
}
#endif

/* Solve top-3 & bottom-3 eigenvalues of a tridiagonal (d, e) into out6[6]. */
static cchem_status_t tridiag_extrema6(double* d, double* e, int n, double out6[6]) {
    for (int i = 0; i < 6; i++) out6[i] = 0.0;
#if HAVE_NEON
    double e2_stack[128];
    float f_stack[256];
    double* e2 = (n <= 128) ? e2_stack : malloc((size_t)n * sizeof(double));
    float* df  = (n <= 128) ? f_stack  : malloc((size_t)(2 * n) * sizeof(float));
    if (!e2 || !df) {
        if (e2 && e2 != e2_stack) free(e2);
        if (df && df != f_stack) free(df);
        return CCHEM_ERROR_MEMORY;
    }
    float* e2f = df + n;

    double lo = d[0], hi = d[0];
    for (int i = 0; i < n; i++) {
        double off = (i > 0 ? fabs(e[i - 1]) : 0.0) + (i + 1 < n ? fabs(e[i]) : 0.0);
        if (d[i] - off < lo) lo = d[i] - off;
        if (d[i] + off > hi) hi = d[i] + off;
    }
    double scale = fmax(fabs(lo), fabs(hi));
    if (scale == 0.0 || !isfinite(scale)) {
        if (e2 != e2_stack) free(e2);
        if (df != f_stack) free(df);
        return isfinite(scale) ? CCHEM_OK : CCHEM_ERROR_INVALID_INPUT;
    }
    double inv_scale = 1.0 / scale;
    for (int i = 0; i < n; i++) {
        d[i] *= inv_scale;
        df[i] = (float)d[i];
    }
    for (int i = 0; i < n - 1; i++) {
        double es = e[i] * inv_scale;
        e2[i] = es * es;
        e2f[i] = (float)e2[i];
    }

    int target[6] = {n - 1, n - 2, n - 3, 0, 1, 2};
    double slo = lo * inv_scale - 1e-12;
    double shi = hi * inv_scale + 1e-12;

    /* Stage 1: 20 iterations of 4-wide float32x4_t Sturm (~0.5 us on n=41) */
    float Lf[8], Rf[8];
    float flo = (float)slo - 1e-5f;
    float fhi = (float)shi + 1e-5f;
    for (int s = 0; s < 8; s++) { Lf[s] = flo; Rf[s] = fhi; }
    for (int it = 0; it < 20; it++) {
        float Mf[8];
        for (int s = 0; s < 6; s++) Mf[s] = 0.5f * (Lf[s] + Rf[s]);
        Mf[6] = Mf[7] = 0.0f;
        int cnt[6];
        sturm_count_6_f32_neon(df, e2f, n, vld1q_f32(Mf), vld1q_f32(Mf + 4), cnt);
        for (int s = 0; s < 6; s++) {
            if (cnt[s] <= target[s]) Lf[s] = Mf[s];
            else Rf[s] = Mf[s];
        }
    }

    /* Widen by +-3e-5 (>10x worst-case f32 rounding error) so true eigenvalues are guaranteed inside */
    double L[6], R[6];
    for (int s = 0; s < 6; s++) {
        L[s] = fmax(slo, (double)Lf[s] - 3e-5);
        R[s] = fmin(shi, (double)Rf[s] + 3e-5);
    }

    /* Stage 2: Exact float64x2_t Sturm polish (~36 iters to full 53-bit precision) */
    for (int it = 0; it < 42; it++) {
        double M[6];
        for (int s = 0; s < 6; s++) M[s] = 0.5 * (L[s] + R[s]);
        int cnt[6];
        sturm_count_6_nodiv_neon(d, e2, n,
                                 vld1q_f64(M), vld1q_f64(M + 2), vld1q_f64(M + 4), cnt);
        bool done = true;
        for (int s = 0; s < 6; s++) {
            if (cnt[s] <= target[s]) L[s] = M[s];
            else R[s] = M[s];
            if (R[s] - L[s] > 4.0 * DBL_EPSILON * (fabs(L[s]) + fabs(R[s]) + 1.0)) done = false;
        }
        if (L[1] > L[0]) L[0] = L[1];
        if (L[2] > L[1]) L[1] = L[2];
        if (R[0] < R[1]) R[1] = R[0];
        if (R[1] < R[2]) R[2] = R[1];
        if (L[3] > L[4]) L[4] = L[3];
        if (L[4] > L[5]) L[5] = L[4];
        if (R[4] < R[3]) R[3] = R[4];
        if (R[5] < R[4]) R[4] = R[5];
        if (done) break;
    }
    for (int s = 0; s < 6; s++) out6[s] = 0.5 * (L[s] + R[s]) * scale;
    if (e2 != e2_stack) free(e2);
    if (df != f_stack) free(df);
    return CCHEM_OK;
#else
    double d_stack[128];
    double* d_bak = (n <= 128) ? d_stack : malloc((size_t)n * sizeof(double));
    if (!d_bak) return CCHEM_ERROR_MEMORY;
    memcpy(d_bak, d, (size_t)n * sizeof(double));
    cchem_status_t st = tridiag_dsterf(d, e, n);
    if (st != CCHEM_OK) {
        memcpy(d, d_bak, (size_t)n * sizeof(double));
        st = tridiag_ql_fallback(d, e, n);
    }
    if (st == CCHEM_OK) {
        sort_doubles_asc(d, n);
        for (int i = 0; i < 3; i++) {
            out6[i] = d[n - 1 - i];
            out6[3 + i] = d[i];
        }
    }
    if (d_bak != d_stack) free(d_bak);
    return st;
#endif
}

cchem_status_t fast_symmetric_extrema6(double* a, int n, double out6[6]) {
    if (!a || !out6 || n < 1 || n > MAX_SPECTRUM_ATOMS) return CCHEM_ERROR_INVALID_INPUT;
    for (int i = 0; i < 6; i++) out6[i] = 0.0;
    if (n <= 8) {
        double eig[8];
        cchem_status_t st = fast_symmetric_eigenvalues(a, n, eig);
        if (st != CCHEM_OK) return st;
        for (int i = 0; i < n && i < 3; i++) {
            out6[i] = eig[n - 1 - i];
            out6[3 + i] = eig[i];
        }
        return CCHEM_OK;
    }

    double stack_buf[384];
    double* buf = (n <= 128) ? stack_buf : malloc((size_t)(3 * n) * sizeof(double));
    if (!buf) return CCHEM_ERROR_MEMORY;
    double* d = buf;
    double* e = buf + n;
    double* w = buf + 2 * n;

    fast_tridiagonalize(a, n, d, e, w);
    cchem_status_t st = tridiag_extrema6(d, e, n, out6);
    if (buf != stack_buf) free(buf);
    return st;
}

/* ============================================================================
 * 2-Lane SoA NEON Householder: Solves Two Symmetric Matrices Simultaneously
 * ============================================================================ */

#if HAVE_NEON
static _Thread_local float64x2_t* g_pair_buf = NULL;
static _Thread_local size_t g_pair_cap = 0;

static float64x2_t* ensure_pair_buf(size_t count) {
    if (count > g_pair_cap) {
        size_t nc = count < 4096 ? 4096 : count;
        float64x2_t* p = realloc(g_pair_buf, nc * sizeof(float64x2_t));
        if (!p) return NULL;
        g_pair_buf = p;
        g_pair_cap = nc;
    }
    return g_pair_buf;
}

static bool tridiag_pair_neon(const double* a0, const double* a1, int n,
                              double* d0, double* e0, double* d1, double* e1) {
    size_t nn = (size_t)n * (size_t)n;
    float64x2_t* ap = ensure_pair_buf(nn + (size_t)(3 * n));
    if (!ap) return false;
    float64x2_t* dp = ap + nn;
    float64x2_t* ep = dp + n;
    float64x2_t* wp = ep + n;

    /* Pack upper triangle of both matrices into float64x2_t lanes */
    for (int i = 0; i < n; i++) {
        const double* r0 = a0 + (size_t)i * (size_t)n;
        const double* r1 = a1 + (size_t)i * (size_t)n;
        float64x2_t* rp = ap + (size_t)i * (size_t)n;
        for (int j = i; j < n; j++) {
            rp[j] = vsetq_lane_f64(r1[j], vdupq_n_f64(r0[j]), 1);
        }
    }

    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one  = vdupq_n_f64(1.0);
    const uint64x2_t sign_bit_mask = vdupq_n_u64(0x8000000000000000ULL);

    for (int k = 0; k < n; k++) {
        dp[k] = ap[(size_t)k * (size_t)n + (size_t)k];
        ep[k] = zero;
        if (k + 1 == n) break;
        float64x2_t* v = ap + (size_t)k * (size_t)n;
        int first = k + 1;
        float64x2_t n0 = zero, n1 = zero;
        int i = first + 1;
        for (; i + 1 < n; i += 2) {
            n0 = vfmaq_f64(n0, v[i],     v[i]);
            n1 = vfmaq_f64(n1, v[i + 1], v[i + 1]);
        }
        if (i < n) n0 = vfmaq_f64(n0, v[i], v[i]);
        float64x2_t norm2 = vaddq_f64(n0, n1);
        if (vgetq_lane_f64(norm2, 0) == 0.0 && vgetq_lane_f64(norm2, 1) == 0.0) {
            ep[k] = v[first];
            continue;
        }
        float64x2_t vf = v[first];
        float64x2_t norm = vsqrtq_f64(vfmaq_f64(norm2, vf, vf));
        uint64x2_t sbit = vandq_u64(vreinterpretq_u64_f64(vf), sign_bit_mask);
        float64x2_t ek = vreinterpretq_f64_u64(
            veorq_u64(vreinterpretq_u64_f64(norm), veorq_u64(sbit, sign_bit_mask)));
        uint64x2_t active = vcgtq_f64(norm2, zero);
        ep[k] = vbslq_f64(active, ek, vf);
        vf = vbslq_f64(active, vsubq_f64(vf, ek), zero);
        v[first] = vf;
        float64x2_t denom = vmulq_f64(norm, vabsq_f64(vf));
        float64x2_t beta = vbslq_f64(active, vdivq_f64(one, vbslq_f64(active, denom, one)), zero);

        memset(wp + first, 0, (size_t)(n - first) * sizeof(float64x2_t));
        float64x2_t vw = zero;
        /* 4-accumulator unrolled matvec breaks the 3-cycle FMA dependency chain */
        for (i = first; i < n; i++) {
            float64x2_t* row = ap + (size_t)i * (size_t)n;
            float64x2_t vi = v[i];
            float64x2_t t0 = vfmaq_f64(wp[i], row[i], vi);
            float64x2_t t1 = zero, t2 = zero, t3 = zero;
            int j = i + 1;
            for (; j + 3 < n; j += 4) {
                float64x2_t a0 = row[j],     a1 = row[j + 1];
                float64x2_t a2 = row[j + 2], a3 = row[j + 3];
                t0 = vfmaq_f64(t0, a0, v[j]);
                t1 = vfmaq_f64(t1, a1, v[j + 1]);
                t2 = vfmaq_f64(t2, a2, v[j + 2]);
                t3 = vfmaq_f64(t3, a3, v[j + 3]);
                wp[j]     = vfmaq_f64(wp[j],     a0, vi);
                wp[j + 1] = vfmaq_f64(wp[j + 1], a1, vi);
                wp[j + 2] = vfmaq_f64(wp[j + 2], a2, vi);
                wp[j + 3] = vfmaq_f64(wp[j + 3], a3, vi);
            }
            for (; j < n; j++) {
                float64x2_t aij = row[j];
                t0 = vfmaq_f64(t0, aij, v[j]);
                wp[j] = vfmaq_f64(wp[j], aij, vi);
            }
            float64x2_t t = vaddq_f64(vaddq_f64(t0, t1), vaddq_f64(t2, t3));
            float64x2_t wi = vmulq_f64(beta, t);
            wp[i] = wi;
            vw = vfmaq_f64(vw, vi, wi);
        }
        float64x2_t corr = vmulq_f64(half, vmulq_f64(beta, vw));
        for (i = first; i < n; i++) wp[i] = vfmsq_f64(wp[i], corr, v[i]);

        /* 2-row-blocked rank-2 update: halves L1 read pressure on v[j] and wp[j] */
        for (i = first; i + 1 < n; i += 2) {
            float64x2_t* r0 = ap + (size_t)i * (size_t)n;
            float64x2_t* r1 = r0 + n;
            float64x2_t vi0 = v[i],     wi0 = wp[i];
            float64x2_t vi1 = v[i + 1], wi1 = wp[i + 1];
            r0[i] = vfmsq_f64(vfmsq_f64(r0[i], vi0, wi0), wi0, vi0);
            int j = i + 1;
            for (; j + 1 < n; j += 2) {
                float64x2_t wj0 = wp[j],     vj0 = v[j];
                float64x2_t wj1 = wp[j + 1], vj1 = v[j + 1];
                r0[j]     = vfmsq_f64(vfmsq_f64(r0[j],     vi0, wj0), wi0, vj0);
                r0[j + 1] = vfmsq_f64(vfmsq_f64(r0[j + 1], vi0, wj1), wi0, vj1);
                r1[j]     = vfmsq_f64(vfmsq_f64(r1[j],     vi1, wj0), wi1, vj0);
                r1[j + 1] = vfmsq_f64(vfmsq_f64(r1[j + 1], vi1, wj1), wi1, vj1);
            }
            if (j < n) {
                float64x2_t wj = wp[j], vj = v[j];
                r0[j] = vfmsq_f64(vfmsq_f64(r0[j], vi0, wj), wi0, vj);
                r1[j] = vfmsq_f64(vfmsq_f64(r1[j], vi1, wj), wi1, vj);
            }
        }
        if (i < n) {
            float64x2_t* r0 = ap + (size_t)i * (size_t)n;
            float64x2_t vi0 = v[i], wi0 = wp[i];
            r0[i] = vfmsq_f64(vfmsq_f64(r0[i], vi0, wi0), wi0, vi0);
        }
    }

    for (int i = 0; i < n; i++) {
        d0[i] = vgetq_lane_f64(dp[i], 0);
        d1[i] = vgetq_lane_f64(dp[i], 1);
        e0[i] = vgetq_lane_f64(ep[i], 0);
        e1[i] = vgetq_lane_f64(ep[i], 1);
    }
    return true;
}
#endif

#if HAVE_NEON
/* 12-way Pair NEON Sturm (3x float32x4_t warm-start + 6x float64x2_t polish):
 * evaluates all 12 extreme eigenvalues of BOTH tridiagonals simultaneously,
 * saturating all 4 Apple Silicon NEON pipes (~4.15 us/mat on n=41). */
static inline void sturm_12_f32_neon(const float* restrict d0, const float* restrict e2_0,
                                     const float* restrict d1, const float* restrict e2_1,
                                     int n,
                                     float32x4_t m0, float32x4_t m1, float32x4_t m2,
                                     int c_out0[6], int c_out1[6]) {
    const float32x4_t zero = vdupq_n_f32(0.0f);
    const float32x4_t one_f = vdupq_n_f32(1.0f);
    uint32x4_t c0 = vdupq_n_u32(0), c1 = vdupq_n_u32(0), c2 = vdupq_n_u32(0);

    float32x4_t pm0 = one_f, pm1 = one_f, pm2 = one_f;
    float32x4_t dv0 = vdupq_n_f32(d0[0]);
    float32x4_t dv2 = vdupq_n_f32(d1[0]);
    float32x4_t dv1 = vcombine_f32(vget_low_f32(dv0), vget_low_f32(dv2));
    float32x4_t p0 = vsubq_f32(dv0, m0);
    float32x4_t p1 = vsubq_f32(dv1, m1);
    float32x4_t p2 = vsubq_f32(dv2, m2);

    c0 = vsubq_u32(c0, vcltq_f32(p0, zero));
    c1 = vsubq_u32(c1, vcltq_f32(p1, zero));
    c2 = vsubq_u32(c2, vcltq_f32(p2, zero));

    uint32x4_t s0 = vbslq_u32(vceqq_f32(p0, zero), vreinterpretq_u32_f32(one_f), vreinterpretq_u32_f32(p0));
    uint32x4_t s1 = vbslq_u32(vceqq_f32(p1, zero), vreinterpretq_u32_f32(one_f), vreinterpretq_u32_f32(p1));
    uint32x4_t s2 = vbslq_u32(vceqq_f32(p2, zero), vreinterpretq_u32_f32(one_f), vreinterpretq_u32_f32(p2));

    for (int i = 1; i < n; i++) {
        float32x4_t di0 = vdupq_n_f32(d0[i]), di2 = vdupq_n_f32(d1[i]);
        float32x4_t di1 = vcombine_f32(vget_low_f32(di0), vget_low_f32(di2));
        float32x4_t ei0 = vdupq_n_f32(e2_0[i - 1]), ei2 = vdupq_n_f32(e2_1[i - 1]);
        float32x4_t ei1 = vcombine_f32(vget_low_f32(ei0), vget_low_f32(ei2));

        float32x4_t np0 = vfmsq_f32(vmulq_f32(vsubq_f32(di0, m0), p0), ei0, pm0);
        float32x4_t np1 = vfmsq_f32(vmulq_f32(vsubq_f32(di1, m1), p1), ei1, pm1);
        float32x4_t np2 = vfmsq_f32(vmulq_f32(vsubq_f32(di2, m2), p2), ei2, pm2);
        pm0 = p0; p0 = np0; pm1 = p1; p1 = np1; pm2 = p2; p2 = np2;

        uint32x4_t ns0 = vbslq_u32(vceqq_f32(p0, zero), s0, vreinterpretq_u32_f32(p0));
        uint32x4_t ns1 = vbslq_u32(vceqq_f32(p1, zero), s1, vreinterpretq_u32_f32(p1));
        uint32x4_t ns2 = vbslq_u32(vceqq_f32(p2, zero), s2, vreinterpretq_u32_f32(p2));
        c0 = vsubq_u32(c0, vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(s0, ns0))));
        c1 = vsubq_u32(c1, vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(s1, ns1))));
        c2 = vsubq_u32(c2, vcltzq_s32(vreinterpretq_s32_u32(veorq_u32(s2, ns2))));
        s0 = ns0; s1 = ns1; s2 = ns2;

        if ((i & 15) == 0) {
            float32x4_t i0 = sturm_pow2_inv_f32(vmaxq_f32(vabsq_f32(p0), vabsq_f32(pm0)));
            float32x4_t i1 = sturm_pow2_inv_f32(vmaxq_f32(vabsq_f32(p1), vabsq_f32(pm1)));
            float32x4_t i2 = sturm_pow2_inv_f32(vmaxq_f32(vabsq_f32(p2), vabsq_f32(pm2)));
            p0 = vmulq_f32(p0, i0); pm0 = vmulq_f32(pm0, i0);
            p1 = vmulq_f32(p1, i1); pm1 = vmulq_f32(pm1, i1);
            p2 = vmulq_f32(p2, i2); pm2 = vmulq_f32(pm2, i2);
        }
    }
    c_out0[0] = (int)vgetq_lane_u32(c0, 0); c_out0[1] = (int)vgetq_lane_u32(c0, 1);
    c_out0[2] = (int)vgetq_lane_u32(c0, 2); c_out0[3] = (int)vgetq_lane_u32(c0, 3);
    c_out0[4] = (int)vgetq_lane_u32(c1, 0); c_out0[5] = (int)vgetq_lane_u32(c1, 1);
    c_out1[0] = (int)vgetq_lane_u32(c1, 2); c_out1[1] = (int)vgetq_lane_u32(c1, 3);
    c_out1[2] = (int)vgetq_lane_u32(c2, 0); c_out1[3] = (int)vgetq_lane_u32(c2, 1);
    c_out1[4] = (int)vgetq_lane_u32(c2, 2); c_out1[5] = (int)vgetq_lane_u32(c2, 3);
}

static inline void sturm_12_f64_neon(const double* restrict d0, const double* restrict e2_0,
                                     const double* restrict d1, const double* restrict e2_1,
                                     int n, const double M0[6], const double M1[6],
                                     int c_out0[6], int c_out1[6]) {
    const float64x2_t zero = vdupq_n_f64(0.0), one_f = vdupq_n_f64(1.0);
    float64x2_t m0 = vld1q_f64(M0), m1 = vld1q_f64(M0 + 2), m2 = vld1q_f64(M0 + 4);
    float64x2_t m3 = vld1q_f64(M1), m4 = vld1q_f64(M1 + 2), m5 = vld1q_f64(M1 + 4);
    uint64x2_t c0 = vdupq_n_u64(0), c1 = vdupq_n_u64(0), c2 = vdupq_n_u64(0);
    uint64x2_t c3 = vdupq_n_u64(0), c4 = vdupq_n_u64(0), c5 = vdupq_n_u64(0);
    float64x2_t pm0 = one_f, pm1 = one_f, pm2 = one_f, pm3 = one_f, pm4 = one_f, pm5 = one_f;
    float64x2_t dv0 = vdupq_n_f64(d0[0]), dv1 = vdupq_n_f64(d1[0]);
    float64x2_t p0 = vsubq_f64(dv0, m0), p1 = vsubq_f64(dv0, m1), p2 = vsubq_f64(dv0, m2);
    float64x2_t p3 = vsubq_f64(dv1, m3), p4 = vsubq_f64(dv1, m4), p5 = vsubq_f64(dv1, m5);

    c0 = vsubq_u64(c0, vcltq_f64(p0, zero)); c1 = vsubq_u64(c1, vcltq_f64(p1, zero)); c2 = vsubq_u64(c2, vcltq_f64(p2, zero));
    c3 = vsubq_u64(c3, vcltq_f64(p3, zero)); c4 = vsubq_u64(c4, vcltq_f64(p4, zero)); c5 = vsubq_u64(c5, vcltq_f64(p5, zero));

    uint64x2_t s0 = vbslq_u64(vceqq_f64(p0, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p0));
    uint64x2_t s1 = vbslq_u64(vceqq_f64(p1, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p1));
    uint64x2_t s2 = vbslq_u64(vceqq_f64(p2, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p2));
    uint64x2_t s3 = vbslq_u64(vceqq_f64(p3, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p3));
    uint64x2_t s4 = vbslq_u64(vceqq_f64(p4, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p4));
    uint64x2_t s5 = vbslq_u64(vceqq_f64(p5, zero), vreinterpretq_u64_f64(one_f), vreinterpretq_u64_f64(p5));

    for (int i = 1; i < n; i++) {
        float64x2_t di0 = vdupq_n_f64(d0[i]), ei0 = vdupq_n_f64(e2_0[i - 1]);
        float64x2_t di1 = vdupq_n_f64(d1[i]), ei1 = vdupq_n_f64(e2_1[i - 1]);
        float64x2_t np0 = vfmsq_f64(vmulq_f64(vsubq_f64(di0, m0), p0), ei0, pm0);
        float64x2_t np1 = vfmsq_f64(vmulq_f64(vsubq_f64(di0, m1), p1), ei0, pm1);
        float64x2_t np2 = vfmsq_f64(vmulq_f64(vsubq_f64(di0, m2), p2), ei0, pm2);
        float64x2_t np3 = vfmsq_f64(vmulq_f64(vsubq_f64(di1, m3), p3), ei1, pm3);
        float64x2_t np4 = vfmsq_f64(vmulq_f64(vsubq_f64(di1, m4), p4), ei1, pm4);
        float64x2_t np5 = vfmsq_f64(vmulq_f64(vsubq_f64(di1, m5), p5), ei1, pm5);
        pm0 = p0; p0 = np0; pm1 = p1; p1 = np1; pm2 = p2; p2 = np2;
        pm3 = p3; p3 = np3; pm4 = p4; p4 = np4; pm5 = p5; p5 = np5;

        uint64x2_t ns0 = vbslq_u64(vceqq_f64(p0, zero), s0, vreinterpretq_u64_f64(p0));
        uint64x2_t ns1 = vbslq_u64(vceqq_f64(p1, zero), s1, vreinterpretq_u64_f64(p1));
        uint64x2_t ns2 = vbslq_u64(vceqq_f64(p2, zero), s2, vreinterpretq_u64_f64(p2));
        uint64x2_t ns3 = vbslq_u64(vceqq_f64(p3, zero), s3, vreinterpretq_u64_f64(p3));
        uint64x2_t ns4 = vbslq_u64(vceqq_f64(p4, zero), s4, vreinterpretq_u64_f64(p4));
        uint64x2_t ns5 = vbslq_u64(vceqq_f64(p5, zero), s5, vreinterpretq_u64_f64(p5));
        c0 = vsubq_u64(c0, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s0, ns0))));
        c1 = vsubq_u64(c1, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s1, ns1))));
        c2 = vsubq_u64(c2, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s2, ns2))));
        c3 = vsubq_u64(c3, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s3, ns3))));
        c4 = vsubq_u64(c4, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s4, ns4))));
        c5 = vsubq_u64(c5, vcltzq_s64(vreinterpretq_s64_u64(veorq_u64(s5, ns5))));
        s0 = ns0; s1 = ns1; s2 = ns2; s3 = ns3; s4 = ns4; s5 = ns5;

        if ((i & 31) == 0) {
            float64x2_t i0 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p0), vabsq_f64(pm0)));
            float64x2_t i1 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p1), vabsq_f64(pm1)));
            float64x2_t i2 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p2), vabsq_f64(pm2)));
            float64x2_t i3 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p3), vabsq_f64(pm3)));
            float64x2_t i4 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p4), vabsq_f64(pm4)));
            float64x2_t i5 = sturm_pow2_inv_f64(vmaxq_f64(vabsq_f64(p5), vabsq_f64(pm5)));
            p0 = vmulq_f64(p0, i0); pm0 = vmulq_f64(pm0, i0);
            p1 = vmulq_f64(p1, i1); pm1 = vmulq_f64(pm1, i1);
            p2 = vmulq_f64(p2, i2); pm2 = vmulq_f64(pm2, i2);
            p3 = vmulq_f64(p3, i3); pm3 = vmulq_f64(pm3, i3);
            p4 = vmulq_f64(p4, i4); pm4 = vmulq_f64(pm4, i4);
            p5 = vmulq_f64(p5, i5); pm5 = vmulq_f64(pm5, i5);
        }
    }
    c_out0[0] = (int)vgetq_lane_u64(c0, 0); c_out0[1] = (int)vgetq_lane_u64(c0, 1);
    c_out0[2] = (int)vgetq_lane_u64(c1, 0); c_out0[3] = (int)vgetq_lane_u64(c1, 1);
    c_out0[4] = (int)vgetq_lane_u64(c2, 0); c_out0[5] = (int)vgetq_lane_u64(c2, 1);
    c_out1[0] = (int)vgetq_lane_u64(c3, 0); c_out1[1] = (int)vgetq_lane_u64(c3, 1);
    c_out1[2] = (int)vgetq_lane_u64(c4, 0); c_out1[3] = (int)vgetq_lane_u64(c4, 1);
    c_out1[4] = (int)vgetq_lane_u64(c5, 0); c_out1[5] = (int)vgetq_lane_u64(c5, 1);
}

static cchem_status_t tridiag_extrema12_pair_neon(double* d0, double* e0,
                                                  double* d1, double* e1,
                                                  int n, double out0[6], double out1[6]) {
    double lo0 = d0[0], hi0 = d0[0], lo1 = d1[0], hi1 = d1[0];
    for (int i = 0; i < n; i++) {
        double off0 = (i > 0 ? fabs(e0[i - 1]) : 0.0) + (i + 1 < n ? fabs(e0[i]) : 0.0);
        double off1 = (i > 0 ? fabs(e1[i - 1]) : 0.0) + (i + 1 < n ? fabs(e1[i]) : 0.0);
        if (d0[i] - off0 < lo0) lo0 = d0[i] - off0;
        if (d0[i] + off0 > hi0) hi0 = d0[i] + off0;
        if (d1[i] - off1 < lo1) lo1 = d1[i] - off1;
        if (d1[i] + off1 > hi1) hi1 = d1[i] + off1;
    }
    double sc0 = fmax(fabs(lo0), fabs(hi0)), sc1 = fmax(fabs(lo1), fabs(hi1));
    if (sc0 == 0.0 || !isfinite(sc0) || sc1 == 0.0 || !isfinite(sc1)) {
        cchem_status_t s0 = tridiag_extrema6(d0, e0, n, out0);
        cchem_status_t s1 = tridiag_extrema6(d1, e1, n, out1);
        return (s0 == CCHEM_OK) ? s1 : s0;
    }

    double e2_stack[256];
    float f_stack[512];
    double* e2_0 = (n <= 128) ? e2_stack : malloc((size_t)(2 * n) * sizeof(double));
    float* df0   = (n <= 128) ? f_stack  : malloc((size_t)(4 * n) * sizeof(float));
    if (!e2_0 || !df0) {
        if (e2_0 && e2_0 != e2_stack) free(e2_0);
        if (df0 && df0 != f_stack) free(df0);
        return CCHEM_ERROR_MEMORY;
    }
    double* e2_1 = e2_0 + n;
    float* e2f0 = df0 + n;
    float* df1  = df0 + 2 * n;
    float* e2f1 = df0 + 3 * n;

    double is0 = 1.0 / sc0, is1 = 1.0 / sc1;
    for (int i = 0; i < n; i++) {
        d0[i] *= is0; df0[i] = (float)d0[i];
        d1[i] *= is1; df1[i] = (float)d1[i];
    }
    for (int i = 0; i < n - 1; i++) {
        double a = e0[i] * is0, b = e1[i] * is1;
        e2_0[i] = a * a; e2f0[i] = (float)e2_0[i];
        e2_1[i] = b * b; e2f1[i] = (float)e2_1[i];
    }

    int target[6] = {n - 1, n - 2, n - 3, 0, 1, 2};
    double slo0 = lo0 * is0 - 1e-12, shi0 = hi0 * is0 + 1e-12;
    double slo1 = lo1 * is1 - 1e-12, shi1 = hi1 * is1 + 1e-12;
    float Lf0[6], Rf0[6], Lf1[6], Rf1[6];
    for (int s = 0; s < 6; s++) {
        Lf0[s] = (float)slo0 - 1e-5f; Rf0[s] = (float)shi0 + 1e-5f;
        Lf1[s] = (float)slo1 - 1e-5f; Rf1[s] = (float)shi1 + 1e-5f;
    }
    for (int it = 0; it < 20; it++) {
        float Mf[12];
        for (int s = 0; s < 6; s++) {
            Mf[s]     = 0.5f * (Lf0[s] + Rf0[s]);
            Mf[6 + s] = 0.5f * (Lf1[s] + Rf1[s]);
        }
        int c0[6], c1[6];
        sturm_12_f32_neon(df0, e2f0, df1, e2f1, n,
                          vld1q_f32(Mf), vld1q_f32(Mf + 4), vld1q_f32(Mf + 8), c0, c1);
        for (int s = 0; s < 6; s++) {
            if (c0[s] <= target[s]) Lf0[s] = Mf[s];     else Rf0[s] = Mf[s];
            if (c1[s] <= target[s]) Lf1[s] = Mf[6 + s]; else Rf1[s] = Mf[6 + s];
        }
    }

    double L0[6], R0[6], L1[6], R1[6];
    for (int s = 0; s < 6; s++) {
        L0[s] = fmax(slo0, (double)Lf0[s] - 3e-5); R0[s] = fmin(shi0, (double)Rf0[s] + 3e-5);
        L1[s] = fmax(slo1, (double)Lf1[s] - 3e-5); R1[s] = fmin(shi1, (double)Rf1[s] + 3e-5);
    }
    for (int it = 0; it < 42; it++) {
        double M0[6], M1[6];
        for (int s = 0; s < 6; s++) {
            M0[s] = 0.5 * (L0[s] + R0[s]);
            M1[s] = 0.5 * (L1[s] + R1[s]);
        }
        int c0[6], c1[6];
        sturm_12_f64_neon(d0, e2_0, d1, e2_1, n, M0, M1, c0, c1);
        bool done = true;
        for (int s = 0; s < 6; s++) {
            if (c0[s] <= target[s]) L0[s] = M0[s]; else R0[s] = M0[s];
            if (c1[s] <= target[s]) L1[s] = M1[s]; else R1[s] = M1[s];
            if (R0[s] - L0[s] > 4.0 * DBL_EPSILON * (fabs(L0[s]) + fabs(R0[s]) + 1.0)) done = false;
            if (R1[s] - L1[s] > 4.0 * DBL_EPSILON * (fabs(L1[s]) + fabs(R1[s]) + 1.0)) done = false;
        }
        if (L0[1] > L0[0]) L0[0] = L0[1]; if (L0[2] > L0[1]) L0[1] = L0[2];
        if (R0[0] < R0[1]) R0[1] = R0[0]; if (R0[1] < R0[2]) R0[2] = R0[1];
        if (L0[3] > L0[4]) L0[4] = L0[3]; if (L0[4] > L0[5]) L0[5] = L0[4];
        if (R0[4] < R0[3]) R0[3] = R0[4]; if (R0[5] < R0[4]) R0[4] = R0[5];
        if (L1[1] > L1[0]) L1[0] = L1[1]; if (L1[2] > L1[1]) L1[1] = L1[2];
        if (R1[0] < R1[1]) R1[1] = R1[0]; if (R1[1] < R1[2]) R1[2] = R1[1];
        if (L1[3] > L1[4]) L1[4] = L1[3]; if (L1[4] > L1[5]) L1[5] = L1[4];
        if (R1[4] < R1[3]) R1[3] = R1[4]; if (R1[5] < R1[4]) R1[4] = R1[5];
        if (done) break;
    }
    for (int s = 0; s < 6; s++) {
        out0[s] = 0.5 * (L0[s] + R0[s]) * sc0;
        out1[s] = 0.5 * (L1[s] + R1[s]) * sc1;
    }
    if (e2_0 != e2_stack) free(e2_0);
    if (df0 != f_stack) free(df0);
    return CCHEM_OK;
}

/* 2-lane lockstep ARM NEON DSTERF: advances BOTH tridiagonals' inner QL sweeps
 * simultaneously via vdivq_f64 (~1.8x faster/mat with < 3e-14 accuracy). */
static bool tridiag_dsterf_pair_neon(double* restrict d0, const double* restrict e0,
                                     double* restrict d1, const double* restrict e1,
                                     int n) {
    if (n <= 1) return true;
    double anorm0 = 0.0, anorm1 = 0.0;
    for (int i = 0; i < n; i++) {
        double a0 = fabs(d0[i]), a1 = fabs(d1[i]);
        if (a0 > anorm0) anorm0 = a0;
        if (a1 > anorm1) anorm1 = a1;
        if (i + 1 < n) {
            double b0 = fabs(e0[i]), b1 = fabs(e1[i]);
            if (b0 > anorm0) anorm0 = b0;
            if (b1 > anorm1) anorm1 = b1;
        }
    }
    /* Fall back to individual tridiag_dsterf on zero, non-finite, or extreme-scale inputs */
    if (!isfinite(anorm0) || !isfinite(anorm1) ||
        anorm0 == 0.0 || anorm1 == 0.0 ||
        anorm0 > 1e100 || anorm0 < 1e-100 ||
        anorm1 > 1e100 || anorm1 < 1e-100) {
        return false;
    }

    double e2_stack[256];
    double* e2_0 = (n <= 128) ? e2_stack : malloc((size_t)(2 * n) * sizeof(double));
    if (!e2_0) return false;
    double* e2_1 = e2_0 + n;

    for (int i = 0; i < n - 1; i++) {
        e2_0[i] = e0[i] * e0[i];
        e2_1[i] = e1[i] * e1[i];
    }
    e2_0[n - 1] = e2_1[n - 1] = 0.0;

    const double eps2 = DBL_EPSILON * DBL_EPSILON;
    const float64x2_t one = vdupq_n_f64(1.0);
    int l1_0 = 0, l1_1 = 0, j0 = 0, j1 = 0, maxit = 30 * n;
    bool ok = true;

    while (l1_0 < n && l1_1 < n) {
        int l0 = l1_0, m0 = l0;
        while (l1_0 < n) {
            l0 = l1_0; m0 = l0;
            while (m0 < n - 1) {
                if (fabs(e2_0[m0]) <= eps2 * fabs(d0[m0] * d0[m0 + 1]) + DBL_MIN) { e2_0[m0] = 0.0; break; }
                m0++;
            }
            if (m0 == l0) { l1_0 = m0 + 1; continue; }
            if (m0 == l0 + 1) {
                double tr = 0.5 * (d0[l0] + d0[l0 + 1]), df = 0.5 * (d0[l0] - d0[l0 + 1]);
                double rad = sqrt(df * df + e2_0[l0]);
                d0[l0] = tr - rad; d0[l0 + 1] = tr + rad; e2_0[l0] = 0.0;
                l1_0 = m0 + 1; continue;
            }
            break;
        }
        int l1 = l1_1, m1 = l1;
        while (l1_1 < n) {
            l1 = l1_1; m1 = l1;
            while (m1 < n - 1) {
                if (fabs(e2_1[m1]) <= eps2 * fabs(d1[m1] * d1[m1 + 1]) + DBL_MIN) { e2_1[m1] = 0.0; break; }
                m1++;
            }
            if (m1 == l1) { l1_1 = m1 + 1; continue; }
            if (m1 == l1 + 1) {
                double tr = 0.5 * (d1[l1] + d1[l1 + 1]), df = 0.5 * (d1[l1] - d1[l1 + 1]);
                double rad = sqrt(df * df + e2_1[l1]);
                d1[l1] = tr - rad; d1[l1 + 1] = tr + rad; e2_1[l1] = 0.0;
                l1_1 = m1 + 1; continue;
            }
            break;
        }
        if (l1_0 >= n || l1_1 >= n) break;
        if (++j0 > maxit || ++j1 > maxit) { ok = false; break; }

        if (fabs(d0[m0]) < fabs(d0[l0])) {
            for (int a = l0, b = m0; a < b; a++, b--) { double t = d0[a]; d0[a] = d0[b]; d0[b] = t; }
            for (int a = l0, b = m0 - 1; a < b; a++, b--) { double t = e2_0[a]; e2_0[a] = e2_0[b]; e2_0[b] = t; }
        }
        if (fabs(d1[m1]) < fabs(d1[l1])) {
            for (int a = l1, b = m1; a < b; a++, b--) { double t = d1[a]; d1[a] = d1[b]; d1[b] = t; }
            for (int a = l1, b = m1 - 1; a < b; a++, b--) { double t = e2_1[a]; e2_1[a] = e2_1[b]; e2_1[b] = t; }
        }

        double rte0 = sqrt(e2_0[l0]), rte1 = sqrt(e2_1[l1]);
        double sg0 = (d0[l0 + 1] - d0[l0]) / (2.0 * rte0);
        double sg1 = (d1[l1 + 1] - d1[l1]) / (2.0 * rte1);
        sg0 = d0[l0] - rte0 / (sg0 + copysign(sqrt(sg0 * sg0 + 1.0), sg0));
        sg1 = d1[l1] - rte1 / (sg1 + copysign(sqrt(sg1 * sg1 + 1.0), sg1));

        float64x2_t sigma = vsetq_lane_f64(sg1, vdupq_n_f64(sg0), 1);
        float64x2_t c = one, s = vdupq_n_f64(0.0);
        float64x2_t gamma = vsubq_f64(vsetq_lane_f64(d1[m1], vdupq_n_f64(d0[m0]), 1), sigma);
        float64x2_t p = vmulq_f64(gamma, gamma);

        int len0 = m0 - l0, len1 = m1 - l1;
        int common = len0 < len1 ? len0 : len1;

        for (int step = 0; step < common; step++) {
            int i0 = m0 - 1 - step, i1 = m1 - 1 - step;
            float64x2_t bb = vsetq_lane_f64(e2_1[i1], vdupq_n_f64(e2_0[i0]), 1);
            float64x2_t rr = vaddq_f64(p, bb);
            if (step != 0) {
                float64x2_t ne = vmulq_f64(s, rr);
                e2_0[i0 + 1] = vgetq_lane_f64(ne, 0);
                e2_1[i1 + 1] = vgetq_lane_f64(ne, 1);
            }
            float64x2_t oldc = c;
            float64x2_t inv_rr = vdivq_f64(one, rr);
            c = vmulq_f64(p, inv_rr);
            s = vmulq_f64(bb, inv_rr);
            float64x2_t oldgam = gamma;
            float64x2_t alpha = vsetq_lane_f64(d1[i1], vdupq_n_f64(d0[i0]), 1);
            gamma = vfmsq_f64(vmulq_f64(c, vsubq_f64(alpha, sigma)), s, oldgam);
            float64x2_t nd = vaddq_f64(oldgam, vsubq_f64(alpha, gamma));
            d0[i0 + 1] = vgetq_lane_f64(nd, 0);
            d1[i1 + 1] = vgetq_lane_f64(nd, 1);
            uint64x2_t nz = vtstq_u64(vreinterpretq_u64_f64(c), vreinterpretq_u64_f64(c));
            float64x2_t safe_c = vbslq_f64(nz, c, one);
            p = vbslq_f64(nz, vdivq_f64(vmulq_f64(gamma, gamma), safe_c), vmulq_f64(oldc, bb));
        }

        double c0 = vgetq_lane_f64(c, 0), s0 = vgetq_lane_f64(s, 0);
        double g0 = vgetq_lane_f64(gamma, 0), p0 = vgetq_lane_f64(p, 0);
        for (int i0 = m0 - 1 - common; i0 >= l0; i0--) {
            double bb = e2_0[i0], rr = p0 + bb;
            e2_0[i0 + 1] = s0 * rr;
            double oldc = c0, inv_rr = 1.0 / rr;
            c0 = p0 * inv_rr; s0 = bb * inv_rr;
            double oldgam = g0, alpha = d0[i0];
            g0 = c0 * (alpha - sg0) - s0 * oldgam;
            d0[i0 + 1] = oldgam + (alpha - g0);
            p0 = (c0 != 0.0) ? (g0 * g0) / c0 : oldc * bb;
        }
        e2_0[l0] = s0 * p0; d0[l0] = sg0 + g0;

        double c1 = vgetq_lane_f64(c, 1), s1 = vgetq_lane_f64(s, 1);
        double g1 = vgetq_lane_f64(gamma, 1), p1 = vgetq_lane_f64(p, 1);
        for (int i1 = m1 - 1 - common; i1 >= l1; i1--) {
            double bb = e2_1[i1], rr = p1 + bb;
            e2_1[i1 + 1] = s1 * rr;
            double oldc = c1, inv_rr = 1.0 / rr;
            c1 = p1 * inv_rr; s1 = bb * inv_rr;
            double oldgam = g1, alpha = d1[i1];
            g1 = c1 * (alpha - sg1) - s1 * oldgam;
            d1[i1 + 1] = oldgam + (alpha - g1);
            p1 = (c1 != 0.0) ? (g1 * g1) / c1 : oldc * bb;
        }
        e2_1[l1] = s1 * p1; d1[l1] = sg1 + g1;
    }

    /* Finish any remaining tail subblocks of whichever matrix finished second */
    if (ok && l1_0 < n) {
        int rem = n - l1_0;
        double e_rem_stack[128];
        double* er = (rem <= 128) ? e_rem_stack : malloc((size_t)rem * sizeof(double));
        if (!er) ok = false;
        else {
            for (int i = 0; i < rem - 1; i++) er[i] = sqrt(fmax(0.0, e2_0[l1_0 + i]));
            er[rem - 1] = 0.0;
            if (tridiag_dsterf(d0 + l1_0, er, rem) != CCHEM_OK) ok = false;
            if (er != e_rem_stack) free(er);
        }
    }
    if (ok && l1_1 < n) {
        int rem = n - l1_1;
        double e_rem_stack[128];
        double* er = (rem <= 128) ? e_rem_stack : malloc((size_t)rem * sizeof(double));
        if (!er) ok = false;
        else {
            for (int i = 0; i < rem - 1; i++) er[i] = sqrt(fmax(0.0, e2_1[l1_1 + i]));
            er[rem - 1] = 0.0;
            if (tridiag_dsterf(d1 + l1_1, er, rem) != CCHEM_OK) ok = false;
            if (er != e_rem_stack) free(er);
        }
    }

    if (e2_0 != e2_stack) free(e2_0);
    return ok;
}
#endif

cchem_status_t fast_symmetric_eigenvalues_pair(const double* a0, const double* a1,
                                               int n, double* d0, double* d1) {
    if (!a0 || !a1 || !d0 || !d1 || n < 1 || n > MAX_SPECTRUM_ATOMS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
#if HAVE_NEON
    if (n <= 4) {
        double tmp0[16], tmp1[16];
        memcpy(tmp0, a0, (size_t)n * (size_t)n * sizeof(double));
        memcpy(tmp1, a1, (size_t)n * (size_t)n * sizeof(double));
        cchem_status_t s0 = fast_symmetric_eigenvalues(tmp0, n, d0);
        cchem_status_t s1 = fast_symmetric_eigenvalues(tmp1, n, d1);
        return (s0 == CCHEM_OK) ? s1 : s0;
    }

    double stack_buf[512];
    double* buf = (n <= 128) ? stack_buf : malloc((size_t)(4 * n) * sizeof(double));
    if (!buf) return CCHEM_ERROR_MEMORY;
    double* e0 = buf;
    double* e1 = buf + n;
    double* b0 = buf + 2 * n;
    double* b1 = buf + 3 * n;

    if (!tridiag_pair_neon(a0, a1, n, d0, e0, d1, e1)) {
        if (buf != stack_buf) free(buf);
        return CCHEM_ERROR_MEMORY;
    }
    memcpy(b0, d0, (size_t)n * sizeof(double));
    memcpy(b1, d1, (size_t)n * sizeof(double));

    cchem_status_t s0 = CCHEM_OK, s1 = CCHEM_OK;
    if (!tridiag_dsterf_pair_neon(d0, e0, d1, e1, n)) {
        memcpy(d0, b0, (size_t)n * sizeof(double));
        memcpy(d1, b1, (size_t)n * sizeof(double));
        s0 = tridiag_dsterf(d0, e0, n);
        if (s0 != CCHEM_OK) { memcpy(d0, b0, (size_t)n * sizeof(double)); s0 = tridiag_ql_fallback(d0, e0, n); }
        s1 = tridiag_dsterf(d1, e1, n);
        if (s1 != CCHEM_OK) { memcpy(d1, b1, (size_t)n * sizeof(double)); s1 = tridiag_ql_fallback(d1, e1, n); }
    }
    if (buf != stack_buf) free(buf);
    if (s0 != CCHEM_OK) return s0;
    if (s1 != CCHEM_OK) return s1;
    sort_doubles_asc(d0, n);
    sort_doubles_asc(d1, n);
    return CCHEM_OK;
#else
    size_t nn = (size_t)n * (size_t)n;
    double* tmp = malloc(nn * sizeof(double));
    if (!tmp) return CCHEM_ERROR_MEMORY;
    memcpy(tmp, a0, nn * sizeof(double));
    cchem_status_t s0 = fast_symmetric_eigenvalues(tmp, n, d0);
    if (s0 == CCHEM_OK) {
        memcpy(tmp, a1, nn * sizeof(double));
        s0 = fast_symmetric_eigenvalues(tmp, n, d1);
    }
    free(tmp);
    return s0;
#endif
}

cchem_status_t fast_symmetric_extrema6_pair(const double* a0, const double* a1,
                                            int n, double out0[6], double out1[6]) {
    if (!a0 || !a1 || !out0 || !out1 || n < 1 || n > MAX_SPECTRUM_ATOMS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
#if HAVE_NEON
    if (n <= 8) {
        double tmp0[64], tmp1[64];
        memcpy(tmp0, a0, (size_t)n * (size_t)n * sizeof(double));
        memcpy(tmp1, a1, (size_t)n * (size_t)n * sizeof(double));
        cchem_status_t s0 = fast_symmetric_extrema6(tmp0, n, out0);
        cchem_status_t s1 = fast_symmetric_extrema6(tmp1, n, out1);
        return (s0 == CCHEM_OK) ? s1 : s0;
    }

    double stack_buf[512];
    double* buf = (n <= 128) ? stack_buf : malloc((size_t)(4 * n) * sizeof(double));
    if (!buf) return CCHEM_ERROR_MEMORY;
    double* d0 = buf;
    double* e0 = buf + n;
    double* d1 = buf + 2 * n;
    double* e1 = buf + 3 * n;

    if (!tridiag_pair_neon(a0, a1, n, d0, e0, d1, e1)) {
        if (buf != stack_buf) free(buf);
        return CCHEM_ERROR_MEMORY;
    }
    cchem_status_t st = tridiag_extrema12_pair_neon(d0, e0, d1, e1, n, out0, out1);
    if (buf != stack_buf) free(buf);
    return st;
#else
    size_t nn = (size_t)n * (size_t)n;
    double* tmp = malloc(nn * sizeof(double));
    if (!tmp) return CCHEM_ERROR_MEMORY;
    memcpy(tmp, a0, nn * sizeof(double));
    cchem_status_t s0 = fast_symmetric_extrema6(tmp, n, out0);
    if (s0 == CCHEM_OK) {
        memcpy(tmp, a1, nn * sizeof(double));
        s0 = fast_symmetric_extrema6(tmp, n, out1);
    }
    free(tmp);
    return s0;
#endif
}

#if HAVE_NEON
/* 4-matrix Quad-SoA ARM NEON Householder tridiagonalization directly from shared
 * BCUT off-diagonal base + 4 diagonals (zero base memcpy, 4 independent FMA pipes). */
typedef struct {
    float64x2_t lo;
    float64x2_t hi;
} qelem_t;

static bool tridiag_quad_bcut_neon(const double* restrict base,
                                   const double* restrict dg0, const double* restrict dg1,
                                   const double* restrict dg2, const double* restrict dg3,
                                   int n,
                                   double* d0, double* e0, double* d1, double* e1,
                                   double* d2, double* e2, double* d3, double* e3) {
    size_t nn = (size_t)n * (size_t)n;
    float64x2_t* raw = ensure_pair_buf(2 * (nn + (size_t)(3 * n)));
    if (!raw) return false;
    qelem_t* ap = (qelem_t*)raw;
    qelem_t* dp = ap + nn;
    qelem_t* ep = dp + n;
    qelem_t* wp = ep + n;

    for (int i = 0; i < n; i++) {
        const double* rb = base + (size_t)i * (size_t)n;
        qelem_t* rp = ap + (size_t)i * (size_t)n;
        rp[i].lo = vsetq_lane_f64(dg1[i], vdupq_n_f64(dg0[i]), 1);
        rp[i].hi = vsetq_lane_f64(dg3[i], vdupq_n_f64(dg2[i]), 1);
        for (int j = i + 1; j < n; j++) {
            float64x2_t bv = vdupq_n_f64(rb[j]);
            rp[j].lo = bv;
            rp[j].hi = bv;
        }
    }

    const float64x2_t zero = vdupq_n_f64(0.0);
    const float64x2_t half = vdupq_n_f64(0.5);
    const float64x2_t one  = vdupq_n_f64(1.0);
    const uint64x2_t sign_bit_mask = vdupq_n_u64(0x8000000000000000ULL);

    for (int k = 0; k < n; k++) {
        dp[k] = ap[(size_t)k * (size_t)n + (size_t)k];
        ep[k].lo = zero;
        ep[k].hi = zero;
        if (k + 1 == n) break;
        qelem_t* v = ap + (size_t)k * (size_t)n;
        int first = k + 1;
        float64x2_t n0l = zero, n0h = zero, n1l = zero, n1h = zero;
        int i = first + 1;
        for (; i + 1 < n; i += 2) {
            n0l = vfmaq_f64(n0l, v[i].lo,     v[i].lo);
            n0h = vfmaq_f64(n0h, v[i].hi,     v[i].hi);
            n1l = vfmaq_f64(n1l, v[i + 1].lo, v[i + 1].lo);
            n1h = vfmaq_f64(n1h, v[i + 1].hi, v[i + 1].hi);
        }
        if (i < n) {
            n0l = vfmaq_f64(n0l, v[i].lo, v[i].lo);
            n0h = vfmaq_f64(n0h, v[i].hi, v[i].hi);
        }
        float64x2_t norm2_l = vaddq_f64(n0l, n1l);
        float64x2_t norm2_h = vaddq_f64(n0h, n1h);
        if (vgetq_lane_f64(norm2_l, 0) == 0.0 && vgetq_lane_f64(norm2_l, 1) == 0.0 &&
            vgetq_lane_f64(norm2_h, 0) == 0.0 && vgetq_lane_f64(norm2_h, 1) == 0.0) {
            ep[k] = v[first];
            continue;
        }
        float64x2_t vfl = v[first].lo, vfh = v[first].hi;
        float64x2_t norm_l = vsqrtq_f64(vfmaq_f64(norm2_l, vfl, vfl));
        float64x2_t norm_h = vsqrtq_f64(vfmaq_f64(norm2_h, vfh, vfh));
        uint64x2_t sbit_l = vandq_u64(vreinterpretq_u64_f64(vfl), sign_bit_mask);
        uint64x2_t sbit_h = vandq_u64(vreinterpretq_u64_f64(vfh), sign_bit_mask);
        float64x2_t ekl = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(norm_l), veorq_u64(sbit_l, sign_bit_mask)));
        float64x2_t ekh = vreinterpretq_f64_u64(veorq_u64(vreinterpretq_u64_f64(norm_h), veorq_u64(sbit_h, sign_bit_mask)));
        uint64x2_t act_l = vcgtq_f64(norm2_l, zero);
        uint64x2_t act_h = vcgtq_f64(norm2_h, zero);
        ep[k].lo = vbslq_f64(act_l, ekl, vfl);
        ep[k].hi = vbslq_f64(act_h, ekh, vfh);
        vfl = vbslq_f64(act_l, vsubq_f64(vfl, ekl), zero);
        vfh = vbslq_f64(act_h, vsubq_f64(vfh, ekh), zero);
        v[first].lo = vfl;
        v[first].hi = vfh;
        float64x2_t den_l = vmulq_f64(norm_l, vabsq_f64(vfl));
        float64x2_t den_h = vmulq_f64(norm_h, vabsq_f64(vfh));
        float64x2_t beta_l = vbslq_f64(act_l, vdivq_f64(one, vbslq_f64(act_l, den_l, one)), zero);
        float64x2_t beta_h = vbslq_f64(act_h, vdivq_f64(one, vbslq_f64(act_h, den_h, one)), zero);

        memset(wp + first, 0, (size_t)(n - first) * sizeof(qelem_t));
        float64x2_t vwl = zero, vwh = zero;
        /* 2-col unrolled x 4-matrix matvec = 4 independent NEON FMA streams */
        for (i = first; i < n; i++) {
            qelem_t* row = ap + (size_t)i * (size_t)n;
            float64x2_t vil = v[i].lo, vih = v[i].hi;
            float64x2_t t0l = vfmaq_f64(wp[i].lo, row[i].lo, vil);
            float64x2_t t0h = vfmaq_f64(wp[i].hi, row[i].hi, vih);
            float64x2_t t1l = zero, t1h = zero;
            int j = i + 1;
            for (; j + 1 < n; j += 2) {
                float64x2_t a0l = row[j].lo,     a0h = row[j].hi;
                float64x2_t a1l = row[j + 1].lo, a1h = row[j + 1].hi;
                t0l = vfmaq_f64(t0l, a0l, v[j].lo);
                t0h = vfmaq_f64(t0h, a0h, v[j].hi);
                t1l = vfmaq_f64(t1l, a1l, v[j + 1].lo);
                t1h = vfmaq_f64(t1h, a1h, v[j + 1].hi);
                wp[j].lo     = vfmaq_f64(wp[j].lo,     a0l, vil);
                wp[j].hi     = vfmaq_f64(wp[j].hi,     a0h, vih);
                wp[j + 1].lo = vfmaq_f64(wp[j + 1].lo, a1l, vil);
                wp[j + 1].hi = vfmaq_f64(wp[j + 1].hi, a1h, vih);
            }
            if (j < n) {
                float64x2_t a0l = row[j].lo, a0h = row[j].hi;
                t0l = vfmaq_f64(t0l, a0l, v[j].lo);
                t0h = vfmaq_f64(t0h, a0h, v[j].hi);
                wp[j].lo = vfmaq_f64(wp[j].lo, a0l, vil);
                wp[j].hi = vfmaq_f64(wp[j].hi, a0h, vih);
            }
            float64x2_t wil = vmulq_f64(beta_l, vaddq_f64(t0l, t1l));
            float64x2_t wih = vmulq_f64(beta_h, vaddq_f64(t0h, t1h));
            wp[i].lo = wil;
            wp[i].hi = wih;
            vwl = vfmaq_f64(vwl, vil, wil);
            vwh = vfmaq_f64(vwh, vih, wih);
        }

        float64x2_t corrl = vmulq_f64(half, vmulq_f64(beta_l, vwl));
        float64x2_t corrh = vmulq_f64(half, vmulq_f64(beta_h, vwh));
        for (i = first; i < n; i++) {
            wp[i].lo = vfmsq_f64(wp[i].lo, corrl, v[i].lo);
            wp[i].hi = vfmsq_f64(wp[i].hi, corrh, v[i].hi);
        }

        /* 2-row-blocked Quad-SoA rank-2 update */
        for (i = first; i + 1 < n; i += 2) {
            qelem_t* r0 = ap + (size_t)i * (size_t)n;
            qelem_t* r1 = r0 + n;
            float64x2_t vi0l = v[i].lo,     vi0h = v[i].hi;
            float64x2_t wi0l = wp[i].lo,    wi0h = wp[i].hi;
            float64x2_t vi1l = v[i + 1].lo, vi1h = v[i + 1].hi;
            float64x2_t wi1l = wp[i + 1].lo, wi1h = wp[i + 1].hi;
            r0[i].lo = vfmsq_f64(vfmsq_f64(r0[i].lo, vi0l, wi0l), wi0l, vi0l);
            r0[i].hi = vfmsq_f64(vfmsq_f64(r0[i].hi, vi0h, wi0h), wi0h, vi0h);
            for (int j = i + 1; j < n; j++) {
                float64x2_t vjl = v[j].lo,  vjh = v[j].hi;
                float64x2_t wjl = wp[j].lo, wjh = wp[j].hi;
                r0[j].lo = vfmsq_f64(vfmsq_f64(r0[j].lo, vi0l, wjl), wi0l, vjl);
                r0[j].hi = vfmsq_f64(vfmsq_f64(r0[j].hi, vi0h, wjh), wi0h, vjh);
                r1[j].lo = vfmsq_f64(vfmsq_f64(r1[j].lo, vi1l, wjl), wi1l, vjl);
                r1[j].hi = vfmsq_f64(vfmsq_f64(r1[j].hi, vi1h, wjh), wi1h, vjh);
            }
        }
        if (i < n) {
            qelem_t* r0 = ap + (size_t)i * (size_t)n;
            float64x2_t vi0l = v[i].lo,  vi0h = v[i].hi;
            float64x2_t wi0l = wp[i].lo, wi0h = wp[i].hi;
            r0[i].lo = vfmsq_f64(vfmsq_f64(r0[i].lo, vi0l, wi0l), wi0l, vi0l);
            r0[i].hi = vfmsq_f64(vfmsq_f64(r0[i].hi, vi0h, wi0h), wi0h, vi0h);
        }
    }

    for (int i = 0; i < n; i++) {
        d0[i] = vgetq_lane_f64(dp[i].lo, 0); d1[i] = vgetq_lane_f64(dp[i].lo, 1);
        d2[i] = vgetq_lane_f64(dp[i].hi, 0); d3[i] = vgetq_lane_f64(dp[i].hi, 1);
        e0[i] = vgetq_lane_f64(ep[i].lo, 0); e1[i] = vgetq_lane_f64(ep[i].lo, 1);
        e2[i] = vgetq_lane_f64(ep[i].hi, 0); e3[i] = vgetq_lane_f64(ep[i].hi, 1);
    }
    return true;
}
#endif

cchem_status_t fast_bcut_quad_extrema6(const double* base,
                                       const double* d0, const double* d1,
                                       const double* d2, const double* d3,
                                       int n,
                                       double out0[6], double out1[6],
                                       double out2[6], double out3[6]) {
    if (!base || !d0 || !d1 || !d2 || !d3 || !out0 || !out1 || !out2 || !out3 ||
        n < 1 || n > MAX_SPECTRUM_ATOMS) {
        return CCHEM_ERROR_INVALID_INPUT;
    }
#if HAVE_NEON
    if (n <= 8) {
        double tmp[64];
        const double* dgs[4] = {d0, d1, d2, d3};
        double* outs[4] = {out0, out1, out2, out3};
        for (int q = 0; q < 4; q++) {
            memcpy(tmp, base, (size_t)n * (size_t)n * sizeof(double));
            for (int r = 0; r < n; r++) tmp[(size_t)r * (size_t)n + (size_t)r] = dgs[q][r];
            cchem_status_t st = fast_symmetric_extrema6(tmp, n, outs[q]);
            if (st != CCHEM_OK) return st;
        }
        return CCHEM_OK;
    }

    double stack_buf[1024];
    double* buf = (n <= 128) ? stack_buf : malloc((size_t)(8 * n) * sizeof(double));
    if (!buf) return CCHEM_ERROR_MEMORY;
    double* td0 = buf;
    double* te0 = buf + n;
    double* td1 = buf + 2 * n;
    double* te1 = buf + 3 * n;
    double* td2 = buf + 4 * n;
    double* te2 = buf + 5 * n;
    double* td3 = buf + 6 * n;
    double* te3 = buf + 7 * n;

    if (!tridiag_quad_bcut_neon(base, d0, d1, d2, d3, n,
                                td0, te0, td1, te1, td2, te2, td3, te3)) {
        if (buf != stack_buf) free(buf);
        return CCHEM_ERROR_MEMORY;
    }
    cchem_status_t s0 = tridiag_extrema12_pair_neon(td0, te0, td1, te1, n, out0, out1);
    cchem_status_t s1 = (s0 == CCHEM_OK)
        ? tridiag_extrema12_pair_neon(td2, te2, td3, te3, n, out2, out3)
        : s0;
    if (buf != stack_buf) free(buf);
    return s1;
#else
    size_t nn = (size_t)n * (size_t)n;
    double* tmp = malloc(nn * sizeof(double));
    if (!tmp) return CCHEM_ERROR_MEMORY;
    const double* dgs[4] = {d0, d1, d2, d3};
    double* outs[4] = {out0, out1, out2, out3};
    cchem_status_t st = CCHEM_OK;
    for (int q = 0; q < 4 && st == CCHEM_OK; q++) {
        memcpy(tmp, base, nn * sizeof(double));
        for (int r = 0; r < n; r++) tmp[(size_t)r * (size_t)n + (size_t)r] = dgs[q][r];
        st = fast_symmetric_extrema6(tmp, n, outs[q]);
    }
    free(tmp);
    return st;
#endif
}

/* ============================================================================
 * 4-Row Register-Blocked Branchless NEON SIMD Floyd-Warshall
 * ============================================================================ */

void fast_floyd_warshall(double* d, int n) {
    int active_stack[128];
    int* active = (n <= 128) ? active_stack : malloc((size_t)n * sizeof(int));
    if (!active) return;

    for (int k = 0; k < n; k++) {
        const double* row_k = d + (size_t)k * (size_t)n;
        int na = 0;
        for (int i = 0; i < n; i++) {
            if (i != k && d[(size_t)i * (size_t)n + (size_t)k] < 1e17) {
                active[na++] = i;
            }
        }
        int a_idx = 0;
#if HAVE_NEON
        /* Process 4 active rows simultaneously so each row_k load serves 4 rows */
        for (; a_idx + 3 < na; a_idx += 4) {
            int i0 = active[a_idx], i1 = active[a_idx + 1];
            int i2 = active[a_idx + 2], i3 = active[a_idx + 3];
            double* r0 = d + (size_t)i0 * (size_t)n;
            double* r1 = d + (size_t)i1 * (size_t)n;
            double* r2 = d + (size_t)i2 * (size_t)n;
            double* r3 = d + (size_t)i3 * (size_t)n;
            double d0 = r0[k], d1 = r1[k], d2 = r2[k], d3 = r3[k];
            float64x2_t vd0 = vdupq_n_f64(d0);
            float64x2_t vd1 = vdupq_n_f64(d1);
            float64x2_t vd2 = vdupq_n_f64(d2);
            float64x2_t vd3 = vdupq_n_f64(d3);
            int j = 0;
            for (; j + 3 < n; j += 4) {
                float64x2_t rk0 = vld1q_f64(row_k + j);
                float64x2_t rk1 = vld1q_f64(row_k + j + 2);
                vst1q_f64(r0 + j,     vminq_f64(vld1q_f64(r0 + j),     vaddq_f64(vd0, rk0)));
                vst1q_f64(r0 + j + 2, vminq_f64(vld1q_f64(r0 + j + 2), vaddq_f64(vd0, rk1)));
                vst1q_f64(r1 + j,     vminq_f64(vld1q_f64(r1 + j),     vaddq_f64(vd1, rk0)));
                vst1q_f64(r1 + j + 2, vminq_f64(vld1q_f64(r1 + j + 2), vaddq_f64(vd1, rk1)));
                vst1q_f64(r2 + j,     vminq_f64(vld1q_f64(r2 + j),     vaddq_f64(vd2, rk0)));
                vst1q_f64(r2 + j + 2, vminq_f64(vld1q_f64(r2 + j + 2), vaddq_f64(vd2, rk1)));
                vst1q_f64(r3 + j,     vminq_f64(vld1q_f64(r3 + j),     vaddq_f64(vd3, rk0)));
                vst1q_f64(r3 + j + 2, vminq_f64(vld1q_f64(r3 + j + 2), vaddq_f64(vd3, rk1)));
            }
            if (j + 1 < n) {
                float64x2_t rk0 = vld1q_f64(row_k + j);
                vst1q_f64(r0 + j, vminq_f64(vld1q_f64(r0 + j), vaddq_f64(vd0, rk0)));
                vst1q_f64(r1 + j, vminq_f64(vld1q_f64(r1 + j), vaddq_f64(vd1, rk0)));
                vst1q_f64(r2 + j, vminq_f64(vld1q_f64(r2 + j), vaddq_f64(vd2, rk0)));
                vst1q_f64(r3 + j, vminq_f64(vld1q_f64(r3 + j), vaddq_f64(vd3, rk0)));
                j += 2;
            }
            for (; j < n; j++) {
                double rkj = row_k[j];
                if (d0 + rkj < r0[j]) r0[j] = d0 + rkj;
                if (d1 + rkj < r1[j]) r1[j] = d1 + rkj;
                if (d2 + rkj < r2[j]) r2[j] = d2 + rkj;
                if (d3 + rkj < r3[j]) r3[j] = d3 + rkj;
            }
        }
#endif
        for (; a_idx < na; a_idx++) {
            int i = active[a_idx];
            double* row_i = d + (size_t)i * (size_t)n;
            double dik = row_i[k];
            int j = 0;
#if HAVE_NEON
            float64x2_t vdik = vdupq_n_f64(dik);
            for (; j + 3 < n; j += 4) {
                vst1q_f64(row_i + j,     vminq_f64(vld1q_f64(row_i + j),     vaddq_f64(vdik, vld1q_f64(row_k + j))));
                vst1q_f64(row_i + j + 2, vminq_f64(vld1q_f64(row_i + j + 2), vaddq_f64(vdik, vld1q_f64(row_k + j + 2))));
            }
            if (j + 1 < n) {
                vst1q_f64(row_i + j, vminq_f64(vld1q_f64(row_i + j), vaddq_f64(vdik, vld1q_f64(row_k + j))));
                j += 2;
            }
#endif
            for (; j < n; j++) {
                double cand = dik + row_k[j];
                if (cand < row_i[j]) row_i[j] = cand;
            }
        }
    }
    if (active != active_stack) free(active);
}

/* ============================================================================
 * NEON SIMD Cholesky Factorization & Row-Major Triangular Solve
 * ============================================================================ */

bool fast_cholesky_factor(double* a, int n) {
    double inv_stack[128];
    double* inv = (n <= 128) ? inv_stack : malloc((size_t)n * sizeof(double));
    if (!inv) return false;

    for (int i = 0; i < n; i++) {
        double* row_i = a + (size_t)i * (size_t)n;
        for (int j = 0; j <= i; j++) {
            const double* row_j = a + (size_t)j * (size_t)n;
            double sum = 0.0;
            int k = 0;
#if HAVE_NEON
            float64x2_t acc0 = vdupq_n_f64(0.0);
            float64x2_t acc1 = vdupq_n_f64(0.0);
            for (; k + 3 < j; k += 4) {
                acc0 = vfmaq_f64(acc0, vld1q_f64(row_i + k),     vld1q_f64(row_j + k));
                acc1 = vfmaq_f64(acc1, vld1q_f64(row_i + k + 2), vld1q_f64(row_j + k + 2));
            }
            if (k + 1 < j) {
                acc0 = vfmaq_f64(acc0, vld1q_f64(row_i + k), vld1q_f64(row_j + k));
                k += 2;
            }
            sum = vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
            for (; k < j; k++) sum += row_i[k] * row_j[k];
            double s = row_i[j] - sum;
            if (i == j) {
                if (!isfinite(s) || s <= 1e-14) {
                    if (inv != inv_stack) free(inv);
                    return false;
                }
                double diag = sqrt(s);
                row_i[i] = diag;
                inv[i] = 1.0 / diag;
            } else {
                row_i[j] = s * inv[j];
            }
        }
    }
    if (inv != inv_stack) free(inv);
    return true;
}

void fast_cholesky_solve(const double* l, int n, const double* rhs, double* x) {
    /* Forward solve L y = rhs (row-major NEON dot product) */
    for (int i = 0; i < n; i++) {
        const double* row = l + (size_t)i * (size_t)n;
        double sum = 0.0;
        int k = 0;
#if HAVE_NEON
        float64x2_t acc0 = vdupq_n_f64(0.0);
        float64x2_t acc1 = vdupq_n_f64(0.0);
        for (; k + 3 < i; k += 4) {
            acc0 = vfmaq_f64(acc0, vld1q_f64(row + k),     vld1q_f64(x + k));
            acc1 = vfmaq_f64(acc1, vld1q_f64(row + k + 2), vld1q_f64(x + k + 2));
        }
        if (k + 1 < i) {
            acc0 = vfmaq_f64(acc0, vld1q_f64(row + k), vld1q_f64(x + k));
            k += 2;
        }
        sum = vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
        for (; k < i; k++) sum += row[k] * x[k];
        x[i] = (rhs[i] - sum) / row[i];
    }
    /* Backward solve L^T x = y in contiguous row-major NEON saxpy order */
    for (int i = n - 1; i >= 0; i--) {
        const double* row = l + (size_t)i * (size_t)n;
        double xi = x[i] / row[i];
        x[i] = xi;
        int k = 0;
#if HAVE_NEON
        float64x2_t vxi = vdupq_n_f64(xi);
        for (; k + 3 < i; k += 4) {
            vst1q_f64(x + k,     vfmsq_f64(vld1q_f64(x + k),     vxi, vld1q_f64(row + k)));
            vst1q_f64(x + k + 2, vfmsq_f64(vld1q_f64(x + k + 2), vxi, vld1q_f64(row + k + 2)));
        }
        if (k + 1 < i) {
            vst1q_f64(x + k, vfmsq_f64(vld1q_f64(x + k), vxi, vld1q_f64(row + k)));
            k += 2;
        }
#endif
        for (; k < i; k++) x[k] -= xi * row[k];
    }
}

/* ============================================================================
 * NEON SIMD Shifted Power Iteration for Leading Eigenvector
 * ============================================================================ */

/* Warm-started NEON Cholesky inverse iteration for tight spectral gaps.
 * Refines vec to full ~1e-14 accuracy in 3-4 O(n^2) solves once factored. */
static bool shifted_cholesky_refine(const double* mat, int n, double lam_max, double* vec) {
    size_t nn = (size_t)n * (size_t)n;
    double stack_L[64 * 64];
    double stack_y[64];
    double* L = (n <= 64) ? stack_L : malloc(nn * sizeof(double));
    double* y = (n <= 64) ? stack_y : malloc((size_t)n * sizeof(double));
    if (!L || !y) {
        if (L && L != stack_L) free(L);
        if (y && y != stack_y) free(y);
        return false;
    }

    double base_eps = fmax(1e-7, fabs(lam_max) * 1e-7);
    bool factored = false;
    for (int attempt = 0; attempt < 5; attempt++) {
        double sigma = lam_max + base_eps;
        for (int i = 0; i < n; i++) {
            const double* mrow = mat + (size_t)i * (size_t)n;
            double* lrow = L + (size_t)i * (size_t)n;
            for (int j = 0; j < n; j++) lrow[j] = -mrow[j];
            lrow[i] += sigma;
        }
        if (fast_cholesky_factor(L, n)) {
            factored = true;
            break;
        }
        base_eps *= 10.0;
    }
    if (!factored) {
        if (L != stack_L) free(L);
        if (y != stack_y) free(y);
        return false;
    }

    bool converged = false;
    for (int it = 0; it < 32; it++) {
        fast_cholesky_solve(L, n, vec, y);
        double norm2 = 0.0;
        for (int i = 0; i < n; i++) norm2 += y[i] * y[i];
        if (norm2 <= 0.0 || !isfinite(norm2)) break;
        double inv = 1.0 / sqrt(norm2);
        double ssum = 0.0;
        for (int i = 0; i < n; i++) ssum += y[i];
        if (ssum < 0.0) inv = -inv;
        /* Relative convergence matters for small positive coefficients.
         * Their reciprocals can dominate a Randic-like index. */
        converged = true;
        for (int i = 0; i < n; i++) {
            double nv = y[i] * inv;
            if (fabs(nv - vec[i]) > 1e-13 * fabs(nv)) converged = false;
            vec[i] = nv;
        }
        if (converged) break;
    }

    if (L != stack_L) free(L);
    if (y != stack_y) free(y);
    return converged;
}

bool fast_power_leading_eigenvector(const double* mat, int n, double* vec) {
    if (!mat || !vec || n <= 0) return false;
    if (n == 1) { vec[0] = 1.0; return true; }

    /* Minimal shift so B = mat + shift*I has strictly positive diagonal (>= 0.5)
     * when mat is non-negative off-diagonal (D, DzZ): by Perron-Frobenius,
     * lambda_max + shift strictly dominates |lambda_j + shift| for all j,
     * giving 5-10x faster convergence than a full Gershgorin shift. */
    double min_diag = mat[0];
    double min_off = 0.0;
    for (int i = 0; i < n; i++) {
        const double* row = mat + (size_t)i * (size_t)n;
        if (row[i] < min_diag) min_diag = row[i];
        for (int j = 0; j < n; j++) {
            if (j != i && row[j] < min_off) min_off = row[j];
        }
    }
    double shift;
    if (min_off >= -1e-12) {
        shift = (min_diag < 0.0) ? (-min_diag + 0.5) : 0.5;
    } else {
        double min_gersh = 0.0;
        for (int i = 0; i < n; i++) {
            const double* row = mat + (size_t)i * (size_t)n;
            double off = 0.0;
            for (int j = 0; j < n; j++) if (j != i) off += fabs(row[j]);
            double lb = row[i] - off;
            if (lb < min_gersh) min_gersh = lb;
        }
        shift = (min_gersh < 0.0) ? (-min_gersh + 0.5) : 0.5;
    }

    double stack_y[128];
    double* y = (n <= 128) ? stack_y : malloc((size_t)n * sizeof(double));
    if (!y) return false;

    double inv_sn = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) vec[i] = inv_sn;

    bool converged = false;
    for (int it = 0; it < 150; it++) {
        double norm2 = 0.0;
        int i = 0;
#if HAVE_NEON
        /* 2-row-blocked NEON matvec: halves load traffic on vec[j..j+7] */
        for (; i + 1 < n; i += 2) {
            const double* r0 = mat + (size_t)i * (size_t)n;
            const double* r1 = r0 + n;
            double s0 = shift * vec[i];
            double s1 = shift * vec[i + 1];
            float64x2_t a00 = vdupq_n_f64(0.0), a01 = vdupq_n_f64(0.0);
            float64x2_t a10 = vdupq_n_f64(0.0), a11 = vdupq_n_f64(0.0);
            int j = 0;
            for (; j + 3 < n; j += 4) {
                float64x2_t v0 = vld1q_f64(vec + j);
                float64x2_t v1 = vld1q_f64(vec + j + 2);
                a00 = vfmaq_f64(a00, vld1q_f64(r0 + j),     v0);
                a01 = vfmaq_f64(a01, vld1q_f64(r0 + j + 2), v1);
                a10 = vfmaq_f64(a10, vld1q_f64(r1 + j),     v0);
                a11 = vfmaq_f64(a11, vld1q_f64(r1 + j + 2), v1);
            }
            s0 += vaddvq_f64(vaddq_f64(a00, a01));
            s1 += vaddvq_f64(vaddq_f64(a10, a11));
            for (; j < n; j++) {
                double vj = vec[j];
                s0 += r0[j] * vj;
                s1 += r1[j] * vj;
            }
            y[i]     = s0;
            y[i + 1] = s1;
            norm2 += s0 * s0 + s1 * s1;
        }
#endif
        for (; i < n; i++) {
            const double* row = mat + (size_t)i * (size_t)n;
            double s = shift * vec[i];
            int j = 0;
#if HAVE_NEON
            float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
            for (; j + 3 < n; j += 4) {
                acc0 = vfmaq_f64(acc0, vld1q_f64(row + j),     vld1q_f64(vec + j));
                acc1 = vfmaq_f64(acc1, vld1q_f64(row + j + 2), vld1q_f64(vec + j + 2));
            }
            s += vaddvq_f64(vaddq_f64(acc0, acc1));
#endif
            for (; j < n; j++) s += row[j] * vec[j];
            y[i] = s;
            norm2 += s * s;
        }
        if (norm2 <= 0.0 || !isfinite(norm2)) {
            if (y != stack_y) free(y);
            return false;
        }
        double inv_norm = 1.0 / sqrt(norm2);
        double max_diff = 0.0;
        for (int i = 0; i < n; i++) {
            double nv = y[i] * inv_norm;
            double diff = fabs(nv - vec[i]);
            if (diff > max_diff) max_diff = diff;
            vec[i] = nv;
        }
        if (max_diff < 1e-12) {
            converged = true;
            break;
        }
    }

    if (y != stack_y) free(y);

    if (!converged) {
        size_t nn = (size_t)n * (size_t)n;
        double* work = malloc(nn * sizeof(double));
        double* eig = malloc((size_t)n * sizeof(double));
        if (work && eig) {
            memcpy(work, mat, nn * sizeof(double));
            if (fast_symmetric_eigenvalues(work, n, eig) == CCHEM_OK)
                converged = shifted_cholesky_refine(mat, n, eig[n - 1], vec);
        }
        free(work);
        free(eig);
    }
    return converged;
}

/* ============================================================================
 * Shared Thread-Local Heavy-Atom Graph, BFS & Spectral Cache
 * ============================================================================ */

typedef struct {
    fast_graph_t g;
    const molecule_t* owner;
    uint64_t generation;

    /* Reusable heap capacities to avoid per-molecule malloc/free churn */
    int cap_atoms;
    int cap_n;
    int cap_dir_edges;
    int cap_dist;
    int cap_dzz;
    int* queue;
    double* scratch;
    int cap_scratch;
} fast_graph_arena_t;

static double bond_order_kekule(const bond_t* b) {
    if (b->aromatic || b->type == BOND_AROMATIC) return 1.5;
    if (b->type == BOND_DOUBLE) return 2.0;
    if (b->type == BOND_TRIPLE) return 3.0;
    return 1.0;
}

static bool arena_ensure_base(fast_graph_arena_t* ar, int num_atoms, int n, int heavy_edges) {
    fast_graph_t* g = &ar->g;
    if (num_atoms > ar->cap_atoms) {
        int nc = num_atoms < 64 ? 64 : num_atoms * 2;
        int* p = realloc(g->a2h, (size_t)nc * sizeof(int));
        if (!p) return false;
        g->a2h = p;
        ar->cap_atoms = nc;
    }
    if (n > ar->cap_n) {
        int nc = n < 64 ? 64 : n * 2;
        int* h2a = realloc(g->h2a, (size_t)nc * sizeof(int));
        int* deg = realloc(g->deg, (size_t)nc * sizeof(int));
        int* adj_off = realloc(g->adj_off, (size_t)(nc + 1) * sizeof(int));
        int* comp_id = realloc(g->comp_id, (size_t)nc * sizeof(int));
        int* comp_off = realloc(g->comp_off, (size_t)(nc + 1) * sizeof(int));
        int* comp_nodes = realloc(g->comp_nodes, (size_t)nc * sizeof(int));
        int* queue = realloc(ar->queue, (size_t)nc * sizeof(int));
        double* adj_eig = realloc(g->adj_eig, (size_t)nc * sizeof(double));
        double* adj_vec = realloc(g->adj_vec, (size_t)nc * sizeof(double));
        double* dist_eig = realloc(g->dist_eig, (size_t)nc * sizeof(double));
        double* dist_vec = realloc(g->dist_vec, (size_t)nc * sizeof(double));
        double* dzz_eig = realloc(g->dzz_eig, (size_t)nc * sizeof(double));
        double* dzz_vec = realloc(g->dzz_vec, (size_t)nc * sizeof(double));
        if (!h2a || !deg || !adj_off || !comp_id || !comp_off || !comp_nodes ||
            !queue || !adj_eig || !adj_vec || !dist_eig || !dist_vec ||
            !dzz_eig || !dzz_vec) {
            if (h2a) g->h2a = h2a;
            if (deg) g->deg = deg;
            if (adj_off) g->adj_off = adj_off;
            if (comp_id) g->comp_id = comp_id;
            if (comp_off) g->comp_off = comp_off;
            if (comp_nodes) g->comp_nodes = comp_nodes;
            if (queue) ar->queue = queue;
            if (adj_eig) g->adj_eig = adj_eig;
            if (adj_vec) g->adj_vec = adj_vec;
            if (dist_eig) g->dist_eig = dist_eig;
            if (dist_vec) g->dist_vec = dist_vec;
            if (dzz_eig) g->dzz_eig = dzz_eig;
            if (dzz_vec) g->dzz_vec = dzz_vec;
            return false;
        }
        g->h2a = h2a; g->deg = deg; g->adj_off = adj_off;
        g->comp_id = comp_id; g->comp_off = comp_off; g->comp_nodes = comp_nodes;
        ar->queue = queue;
        g->adj_eig = adj_eig; g->adj_vec = adj_vec;
        g->dist_eig = dist_eig; g->dist_vec = dist_vec;
        g->dzz_eig = dzz_eig; g->dzz_vec = dzz_vec;
        ar->cap_n = nc;
    }
    int dir = 2 * heavy_edges + 1;
    if (dir > ar->cap_dir_edges) {
        int nc = dir < 128 ? 128 : dir * 2;
        int* adj_to = realloc(g->adj_to, (size_t)nc * sizeof(int));
        double* adj_bo = realloc(g->adj_bo, (size_t)nc * sizeof(double));
        if (!adj_to || !adj_bo) {
            if (adj_to) g->adj_to = adj_to;
            if (adj_bo) g->adj_bo = adj_bo;
            return false;
        }
        g->adj_to = adj_to;
        g->adj_bo = adj_bo;
        ar->cap_dir_edges = nc;
    }
    return true;
}

static double* arena_scratch(fast_graph_arena_t* ar, int count) {
    if (count > ar->cap_scratch) {
        int nc = count < 4096 ? 4096 : count;
        double* p = realloc(ar->scratch, (size_t)nc * sizeof(double));
        if (!p) return NULL;
        ar->scratch = p;
        ar->cap_scratch = nc;
    }
    return ar->scratch;
}

static _Thread_local fast_graph_arena_t g_arena;

fast_graph_t* fast_graph_get(const molecule_t* mol) {
    if (!mol) return NULL;
    uint64_t token = descriptor_cache_generation();
    if (token && g_arena.generation == token && g_arena.owner == mol) {
        return &g_arena.g;
    }

    fast_graph_t* g = &g_arena.g;
    g_arena.generation = 0;
    g->bfs_done = false;
    g->paths_done = false;
    g->adj_eig_done = g->adj_eig_ok = false;
    g->adj_vec_done = g->adj_vec_ok = false;
    g->dist_eig_done = g->dist_eig_ok = false;
    g->dist_vec_done = g->dist_vec_ok = false;
    g->dzz_mat_done = false;
    g->dzz_eig_done = g->dzz_eig_ok = false;
    g->dzz_vec_done = g->dzz_vec_ok = false;

    int na = mol->num_atoms;
    int n = 0;
    for (int i = 0; i < na; i++) {
        if (mol->atoms[i].element != ELEM_H) n++;
    }
    int hedges = 0;
    for (int b = 0; b < mol->num_bonds; b++) {
        if (mol->atoms[mol->bonds[b].atom1].element != ELEM_H &&
            mol->atoms[mol->bonds[b].atom2].element != ELEM_H) {
            hedges++;
        }
    }

    g->n = n;
    g->num_atoms = na;
    g->heavy_edges = hedges;
    g->num_comps = 0;
    g->has_dummy = false;

    if (n <= 0) {
        g_arena.owner = mol;
        g_arena.generation = token;
        return g;
    }
    if (!arena_ensure_base(&g_arena, na, n, hedges)) return NULL;

    int idx = 0;
    for (int i = 0; i < na; i++) {
        if (mol->atoms[i].element == ELEM_H) {
            g->a2h[i] = -1;
        } else {
            g->a2h[i] = idx;
            g->h2a[idx] = i;
            g->has_dummy |= mol->atoms[i].element < ELEM_H;
            g->deg[idx] = 0;
            idx++;
        }
    }
    for (int b = 0; b < mol->num_bonds; b++) {
        int u = g->a2h[mol->bonds[b].atom1];
        int w = g->a2h[mol->bonds[b].atom2];
        if (u >= 0 && w >= 0) {
            g->deg[u]++;
            g->deg[w]++;
        }
    }

    int off = 0;
    for (int i = 0; i < n; i++) {
        g->adj_off[i] = off;
        off += g->deg[i];
        g->comp_id[i] = -1;
    }
    g->adj_off[n] = off;

    /* Fill CSR using g->queue as temporary cursor */
    int* cur = g_arena.queue;
    for (int i = 0; i < n; i++) cur[i] = g->adj_off[i];
    for (int b = 0; b < mol->num_bonds; b++) {
        int u = g->a2h[mol->bonds[b].atom1];
        int w = g->a2h[mol->bonds[b].atom2];
        if (u < 0 || w < 0) continue;
        double bo = bond_order_kekule(&mol->bonds[b]);
        int cu = cur[u]++;
        g->adj_to[cu] = w;
        g->adj_bo[cu] = bo;
        int cw = cur[w]++;
        g->adj_to[cw] = u;
        g->adj_bo[cw] = bo;
    }

    /* Connected components */
    int ncomps = 0;
    int cpos = 0;
    int* q = g_arena.queue;
    for (int s = 0; s < n; s++) {
        if (g->comp_id[s] >= 0) continue;
        g->comp_off[ncomps] = cpos;
        int head = 0, tail = 0;
        g->comp_id[s] = ncomps;
        q[tail++] = s;
        while (head < tail) {
            int u = q[head++];
            g->comp_nodes[cpos++] = u;
            for (int e = g->adj_off[u]; e < g->adj_off[u + 1]; e++) {
                int nb = g->adj_to[e];
                if (g->comp_id[nb] < 0) {
                    g->comp_id[nb] = ncomps;
                    q[tail++] = nb;
                }
            }
        }
        ncomps++;
    }
    g->comp_off[ncomps] = cpos;
    g->num_comps = ncomps;

    g_arena.owner = mol;
    g_arena.generation = token;
    return g;
}

int16_t* fast_graph_alloc_bfs(fast_graph_t* g) {
    if (!g || g->n <= 0 || g->n > INT16_MAX) return NULL;
    int n = g->n;
    /* Large distance-only graphs never need the dense Barysz matrix. */
    if (n * n > g_arena.cap_dist) {
        int nc = n < 64 ? 4096 : n * n;
        int16_t* dist = realloc(g->dist, (size_t)nc * sizeof(*dist));
        if (!dist) return NULL;
        g->dist = dist;
        g_arena.cap_dist = nc;
    }
    return g->dist;
}

bool fast_graph_ensure_bfs(fast_graph_t* g) {
    if (!g) return false;
    if (g->bfs_done) return true;
    int n = g->n;
    if (n <= 0) { g->bfs_done = true; return true; }
    if (!fast_graph_alloc_bfs(g)) return false;

    int* q = g_arena.queue;
    for (int s = 0; s < n; s++) {
        int16_t* row = g->dist + (size_t)s * (size_t)n;
        memset(row, -1, (size_t)n * sizeof(int16_t));
        row[s] = 0;
        int head = 0, tail = 0;
        q[tail++] = s;
        while (head < tail) {
            int u = q[head++];
            int16_t dn = (int16_t)(row[u] + 1);
            int e0 = g->adj_off[u], e1 = g->adj_off[u + 1];
            for (int e = e0; e < e1; e++) {
                int nb = g->adj_to[e];
                if (row[nb] < 0) {
                    row[nb] = dn;
                    q[tail++] = nb;
                }
            }
        }
    }
    g->bfs_done = true;
    return true;
}

typedef enum { BLOCK_ADJACENCY, BLOCK_DISTANCE, BLOCK_DZZ } block_type_t;

/* The three graph matrices are block diagonal across disconnected
 * components. An unreachable distance has zero matrix weight. */
static double* component_block(const fast_graph_t* g, block_type_t kind, int c) {
    int first = g->comp_off[c], size = g->comp_off[c+1] - first;
    const int* ids = g->comp_nodes + first;
    double* block = arena_scratch(&g_arena, size * size + size);
    if (!block) return NULL;
    if (kind == BLOCK_ADJACENCY) {
        int* local = g_arena.queue;
        for (int i = 0; i < size; i++) local[ids[i]] = i;
        memset(block, 0, (size_t)size * size * sizeof(*block));
        for (int i = 0; i < size; i++) {
            int u = ids[i];
            for (int e = g->adj_off[u]; e < g->adj_off[u+1]; e++)
                block[i*size + local[g->adj_to[e]]] = 1.;
        }
    } else {
        for (int i = 0; i < size; i++) {
            for (int j = 0; j < size; j++) {
                int k = ids[i]*g->n + ids[j];
                block[i*size+j] = kind == BLOCK_DISTANCE ? g->dist[k] : g->dzz_mat[k];
            }
        }
    }
    return block;
}

/* Project the all-ones vector onto the leading eigenspace. Contributions
 * from strictly smaller blocks must be exactly zero: VR indices take
 * reciprocals. In a tie, each unit direction u contributes (u'1)u. */
static bool component_spectrum(const fast_graph_t* g, block_type_t kind, double* eig, double* vec) {
    double high = -INFINITY;
    for (int c = 0; c < g->num_comps; c++) {
        int first = g->comp_off[c], end = g->comp_off[c+1];
        double* block = component_block(g, kind, c);
        if (!block || fast_symmetric_eigenvalues(block, end-first, eig+first) != CCHEM_OK)
            return false;
        high = fmax(high, eig[end-1]);
    }
    if (g->num_comps == 1) return true;  /* Connected vectors use the sparse iteration. */
    memset(vec, 0, (size_t)g->n * sizeof(*vec));
    double norm2 = 0;
    for (int c = 0; c < g->num_comps; c++) {
        int first = g->comp_off[c], end = g->comp_off[c+1], size = end-first;
        if (high - eig[end-1] > 1e-12 * fmax(1., fabs(high))) continue;
        double* block = component_block(g, kind, c);
        if (!block) return false;
        double* unit = block + size*size;
        for (int j = 0; j < size; j++) unit[j] = 1.;
        if (size > 1 && !shifted_cholesky_refine(block, size, eig[end-1], unit))
            return false;
        double weight = 0.;
        for (int j = 0; j < size; j++) weight += unit[j];
        for (int j = 0; j < size; j++) vec[g->comp_nodes[first+j]] = weight * unit[j];
        norm2 += weight * weight;
    }
    if (!(norm2 > 0) || !isfinite(norm2)) return false;
    double norm = sqrt(norm2);
    for (int i = 0; i < g->n; i++) vec[i] /= norm;
    qsort(eig, (size_t)g->n, sizeof(double), cmp_double_asc);
    return true;
}

bool fast_graph_ensure_adj_eig(fast_graph_t* g) {
    if (!g) return false;
    if (g->adj_eig_done) return g->adj_eig_ok;
    g->adj_eig_done = true;
    if (g->n <= 0 || g->n > MAX_SPECTRUM_ATOMS) return false;
    g->adj_eig_ok = component_spectrum(g, BLOCK_ADJACENCY, g->adj_eig, g->adj_vec);
    if (g->num_comps > 1) {
        g->adj_vec_done = true;
        g->adj_vec_ok = g->adj_eig_ok;
    }
    return g->adj_eig_ok;
}

/* Sparse O(M) shifted power iteration for Adjacency A leading eigenvector,
 * with exact NEON Cholesky inverse-iteration refinement for tight spectral gaps. */
bool fast_graph_ensure_adj_vec(fast_graph_t* g) {
    if (!g) return false;
    if (g->adj_vec_done) return g->adj_vec_ok;
    if (g->num_comps > 1) return fast_graph_ensure_adj_eig(g);
    g->adj_vec_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (n == 1) { g->adj_vec[0] = 1.0; g->adj_vec_ok = true; return true; }

    double* y = arena_scratch(&g_arena, n);
    if (!y) return false;

    /* Minimal Perron-Frobenius shift (0.5) breaks bipartite -lambda_max symmetry
     * without compressing the top spectral gap. */
    const double shift = 0.5;

    double* v = g->adj_vec;
    double inv_sn = 1.0 / sqrt((double)n);
    for (int i = 0; i < n; i++) v[i] = inv_sn;

    bool converged = false;
    for (int it = 0; it < 150; it++) {
        double norm2 = 0.0;
        for (int i = 0; i < n; i++) {
            double s = shift * v[i];
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                s += v[g->adj_to[e]];
            }
            y[i] = s;
            norm2 += s * s;
        }
        double inv_norm = 1.0 / sqrt(norm2);
        converged = true;
        for (int i = 0; i < n; i++) {
            double nv = y[i] * inv_norm;
            if (fabs(nv - v[i]) > 1e-13 * nv) converged = false;
            v[i] = nv;
        }
        if (converged) break;
    }

    if (!converged && fast_graph_ensure_adj_eig(g)) {
        double* mat = arena_scratch(&g_arena, n * n);
        if (mat) {
            memset(mat, 0, (size_t)n * (size_t)n * sizeof(double));
            for (int i = 0; i < n; i++) {
                for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                    mat[(size_t)i * (size_t)n + (size_t)g->adj_to[e]] = 1.0;
                }
            }
            converged = shifted_cholesky_refine(mat, n, g->adj_eig[n - 1], v);
        }
    }
    g->adj_vec_ok = converged;
    return converged;
}

bool fast_graph_ensure_dist_eig(fast_graph_t* g) {
    if (!g) return false;
    if (g->dist_eig_done) return g->dist_eig_ok;
    g->dist_eig_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (!fast_graph_ensure_bfs(g)) return false;
    if (g->num_comps > 1) {
        g->dist_vec_done = true;
        g->dist_eig_ok = component_spectrum(g, BLOCK_DISTANCE, g->dist_eig, g->dist_vec);
        g->dist_vec_ok = g->dist_eig_ok;
        return g->dist_eig_ok;
    }

    double* mat = arena_scratch(&g_arena, n * n);
    if (!mat) return false;
    for (int i = 0; i < n * n; i++) {
        mat[i] = g->dist[i] > 0 ? (double)g->dist[i] : 0.0;
    }
    /* Compute leading eigenvector via fast NEON power iteration BEFORE eigensolve overwrites mat! */
    if (!g->dist_vec_done) {
        g->dist_vec_done = true;
        g->dist_vec_ok = fast_power_leading_eigenvector(mat, n, g->dist_vec);
    }
    if (fast_symmetric_eigenvalues(mat, n, g->dist_eig) != CCHEM_OK) return false;
    g->dist_eig_ok = true;
    return true;
}

bool fast_graph_ensure_dist_vec(fast_graph_t* g) {
    if (!g) return false;
    if (g->dist_vec_done) return g->dist_vec_ok;
    if (g->num_comps > 1) return fast_graph_ensure_dist_eig(g);
    g->dist_vec_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (!fast_graph_ensure_bfs(g)) return false;

    double* mat = arena_scratch(&g_arena, n * n);
    if (!mat) return false;
    for (int i = 0; i < n * n; i++) {
        mat[i] = g->dist[i] > 0 ? (double)g->dist[i] : 0.0;
    }
    g->dist_vec_ok = fast_power_leading_eigenvector(mat, n, g->dist_vec);
    return g->dist_vec_ok;
}

void fast_graph_barysz(const fast_graph_t* g, const double* scale, double* mat) {
    int n = g->n;
    for (int i = 0; i < n*n; i++) mat[i] = 1e18;
    for (int i = 0; i < n; i++) {
        mat[i*n+i] = 0.;
        for (int e = g->adj_off[i]; e < g->adj_off[i+1]; e++) {
            int j = g->adj_to[e];
            mat[i*n+j] = scale[i] * scale[j] / g->adj_bo[e];
        }
    }
    fast_floyd_warshall(mat, n);
    for (int i = 0; i < n*n; i++) if (mat[i] > 1e17) mat[i] = 0.;
    for (int i = 0; i < n; i++) mat[i*n+i] = 1. - scale[i];
}

bool fast_graph_ensure_dzz_mat(const molecule_t* mol, fast_graph_t* g) {
    if (!mol || !g || g->has_dummy) return false;
    if (g->dzz_mat_done) return true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (n * n > g_arena.cap_dzz) {
        int nc = n < 64 ? 4096 : n * n;
        double* dzz = realloc(g->dzz_mat, (size_t)nc * sizeof(*dzz));
        if (!dzz) return false;
        g->dzz_mat = dzz;
        g_arena.cap_dzz = nc;
    }

    double scale[MAX_SPECTRUM_ATOMS];
    for (int i = 0; i < n; i++) scale[i] = 6. / mol->atoms[g->h2a[i]].element;
    fast_graph_barysz(g, scale, g->dzz_mat);
    g->dzz_mat_done = true;
    return true;
}

bool fast_graph_ensure_dzz_eig(const molecule_t* mol, fast_graph_t* g) {
    if (!mol || !g) return false;
    if (g->dzz_eig_done) return g->dzz_eig_ok;
    g->dzz_eig_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (!fast_graph_ensure_dzz_mat(mol, g)) return false;
    if (g->num_comps > 1) {
        g->dzz_vec_done = true;
        g->dzz_eig_ok = component_spectrum(g, BLOCK_DZZ, g->dzz_eig, g->dzz_vec);
        g->dzz_vec_ok = g->dzz_eig_ok;
        return g->dzz_eig_ok;
    }

    double* work = arena_scratch(&g_arena, n * n);
    if (!work) return false;
    memcpy(work, g->dzz_mat, (size_t)n * (size_t)n * sizeof(double));
    if (!g->dzz_vec_done) {
        g->dzz_vec_done = true;
        g->dzz_vec_ok = fast_power_leading_eigenvector(g->dzz_mat, n, g->dzz_vec);
    }
    if (fast_symmetric_eigenvalues(work, n, g->dzz_eig) != CCHEM_OK) return false;
    g->dzz_eig_ok = true;
    return true;
}

bool fast_graph_ensure_dzz_vec(const molecule_t* mol, fast_graph_t* g) {
    if (!mol || !g) return false;
    if (g->dzz_vec_done) return g->dzz_vec_ok;
    if (g->num_comps > 1) return fast_graph_ensure_dzz_eig(mol, g);
    g->dzz_vec_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (!fast_graph_ensure_dzz_mat(mol, g)) return false;
    g->dzz_vec_ok = fast_power_leading_eigenvector(g->dzz_mat, n, g->dzz_vec);
    return g->dzz_vec_ok;
}

bool fast_graph_ensure_dzz_and_dist_eig(const molecule_t* mol, fast_graph_t* g) {
    if (!mol || !g) return false;
    if (g->num_comps > 1)
        return fast_graph_ensure_dzz_eig(mol, g) && fast_graph_ensure_dist_eig(g);
    if (g->dzz_eig_done && g->dist_eig_done) return g->dzz_eig_ok && g->dist_eig_ok;
    if (g->dzz_eig_done) return g->dzz_eig_ok && fast_graph_ensure_dist_eig(g);
    if (g->dist_eig_done) return g->dist_eig_ok && fast_graph_ensure_dzz_eig(mol, g);

    g->dzz_eig_done = true;
    g->dist_eig_done = true;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS) return false;
    if (!fast_graph_ensure_dzz_mat(mol, g)) return false;
    if (!fast_graph_ensure_bfs(g)) return false;

    double* dmat = arena_scratch(&g_arena, n * n);
    if (!dmat) return false;
    for (int i = 0; i < n * n; i++) {
        dmat[i] = g->dist[i] > 0 ? (double)g->dist[i] : 0.0;
    }
    if (!g->dzz_vec_done) {
        g->dzz_vec_done = true;
        g->dzz_vec_ok = fast_power_leading_eigenvector(g->dzz_mat, n, g->dzz_vec);
    }
    if (!g->dist_vec_done) {
        g->dist_vec_done = true;
        g->dist_vec_ok = fast_power_leading_eigenvector(dmat, n, g->dist_vec);
    }
    if (fast_symmetric_eigenvalues_pair(g->dzz_mat, dmat, n, g->dzz_eig, g->dist_eig) != CCHEM_OK) {
        return false;
    }
    g->dzz_eig_ok = true;
    g->dist_eig_ok = true;
    return true;
}

bool fast_graph_ensure_adj_and_lap_eig(fast_graph_t* g, double* lap_eig_out) {
    if (!g || !lap_eig_out) return false;
    int n = g->n;
    if (n <= 0 || n > MAX_SPECTRUM_ATOMS || g->num_comps != 1) return false;
    if (n == 1) {
        if (!g->adj_eig_done) {
            g->adj_eig_done = g->adj_eig_ok = true;
            g->adj_eig[0] = 0.0;
        }
        lap_eig_out[0] = 0.0;
        return true;
    }

    if (g->adj_eig_done) {
        if (!g->adj_eig_ok) return false;
        double* lmat = arena_scratch(&g_arena, n * n);
        if (!lmat) return false;
        memset(lmat, 0, (size_t)n * (size_t)n * sizeof(double));
        for (int i = 0; i < n; i++) {
            lmat[(size_t)i * (size_t)n + (size_t)i] = (double)g->deg[i];
            for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
                int j = g->adj_to[e];
                if (j > i) lmat[(size_t)i * (size_t)n + (size_t)j] = -1.0;
            }
        }
        return fast_symmetric_eigenvalues(lmat, n, lap_eig_out) == CCHEM_OK;
    }

    g->adj_eig_done = true;
    size_t nn = (size_t)n * (size_t)n;
    double* buf = arena_scratch(&g_arena, (int)(2 * nn));
    if (!buf) return false;
    double* amat = buf;
    double* lmat = buf + nn;
    memset(buf, 0, 2 * nn * sizeof(double));
    for (int i = 0; i < n; i++) {
        lmat[(size_t)i * (size_t)n + (size_t)i] = (double)g->deg[i];
        for (int e = g->adj_off[i]; e < g->adj_off[i + 1]; e++) {
            int j = g->adj_to[e];
            if (j > i) {
                amat[(size_t)i * (size_t)n + (size_t)j] = 1.0;
                lmat[(size_t)i * (size_t)n + (size_t)j] = -1.0;
            }
        }
    }
    if (fast_symmetric_eigenvalues_pair(amat, lmat, n, g->adj_eig, lap_eig_out) != CCHEM_OK) {
        return false;
    }
    g->adj_eig_ok = true;
    return true;
}

/* ============================================================================
 * 4-Row-Blocked 8-Wide int16x8_t NEON Floyd-Warshall (Balaban J weights 2..6)
 * ============================================================================ */

void fast_floyd_warshall_i16(int16_t* d, int n) {
    int active_stack[128];
    int* active = (n <= 128) ? active_stack : malloc((size_t)n * sizeof(int));
    if (!active) return;

    for (int k = 0; k < n; k++) {
        const int16_t* row_k = d + (size_t)k * (size_t)n;
        int na = 0;
        for (int i = 0; i < n; i++) {
            if (i != k && d[(size_t)i * (size_t)n + (size_t)k] < 15000) {
                active[na++] = i;
            }
        }
        int a_idx = 0;
#if HAVE_NEON
        for (; a_idx + 3 < na; a_idx += 4) {
            int16_t* r0 = d + (size_t)active[a_idx]     * (size_t)n;
            int16_t* r1 = d + (size_t)active[a_idx + 1] * (size_t)n;
            int16_t* r2 = d + (size_t)active[a_idx + 2] * (size_t)n;
            int16_t* r3 = d + (size_t)active[a_idx + 3] * (size_t)n;
            int16_t d0 = r0[k], d1 = r1[k], d2 = r2[k], d3 = r3[k];
            int16x8_t vd0 = vdupq_n_s16(d0);
            int16x8_t vd1 = vdupq_n_s16(d1);
            int16x8_t vd2 = vdupq_n_s16(d2);
            int16x8_t vd3 = vdupq_n_s16(d3);
            int j = 0;
            for (; j + 7 < n; j += 8) {
                int16x8_t rk = vld1q_s16(row_k + j);
                vst1q_s16(r0 + j, vminq_s16(vld1q_s16(r0 + j), vqaddq_s16(vd0, rk)));
                vst1q_s16(r1 + j, vminq_s16(vld1q_s16(r1 + j), vqaddq_s16(vd1, rk)));
                vst1q_s16(r2 + j, vminq_s16(vld1q_s16(r2 + j), vqaddq_s16(vd2, rk)));
                vst1q_s16(r3 + j, vminq_s16(vld1q_s16(r3 + j), vqaddq_s16(vd3, rk)));
            }
            for (; j < n; j++) {
                int rkj = row_k[j];
                if (d0 + rkj < r0[j]) r0[j] = (int16_t)(d0 + rkj);
                if (d1 + rkj < r1[j]) r1[j] = (int16_t)(d1 + rkj);
                if (d2 + rkj < r2[j]) r2[j] = (int16_t)(d2 + rkj);
                if (d3 + rkj < r3[j]) r3[j] = (int16_t)(d3 + rkj);
            }
        }
#endif
        for (; a_idx < na; a_idx++) {
            int16_t* row_i = d + (size_t)active[a_idx] * (size_t)n;
            int16_t dik = row_i[k];
            int j = 0;
#if HAVE_NEON
            int16x8_t vdik = vdupq_n_s16(dik);
            for (; j + 7 < n; j += 8) {
                vst1q_s16(row_i + j, vminq_s16(vld1q_s16(row_i + j), vqaddq_s16(vdik, vld1q_s16(row_k + j))));
            }
#endif
            for (; j < n; j++) {
                int cand = dik + row_k[j];
                if (cand < row_i[j]) row_i[j] = (int16_t)cand;
            }
        }
    }
    if (active != active_stack) free(active);
}
