/*
 * Matched C -O3 -mcpu=native reference baseline for ppmlhdfe-silicon.
 *
 * Implements the exact same Correia, Guimaraes & Zylkin (2020) weighted 2-way & 3-way
 * structural gravity PPML-HDFE algorithm as `silicon/kernel_ppmlhdfe.py`:
 *   1. Exact iterative sep(fe) all-zero cell pruning + cascading singleton dropping
 *   2. IRLS Poisson PML with warm-started Z, loose-to-tight inner tolerance,
 *      and weighted symmetric MAP with Steffensen/Aitken acceleration
 *   3. Weighted Gram matrix (X'WX), partial-pivot Gauss-Jordan, exact ppmlhdfe
 *      vce_asymptotic HC1 & CRV1 clustered SEs, and exact Poisson log-likelihood
 *   4. 17-significant-digit scientific stdout (%.16e) + hardware CNTVCT_EL0 timing
 */

#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_U64 0x313046484C4D5050ULL /* "PPMLHF01" */
#define MAX_K 16
#define MAX_IRLS_ITERS 100
#define MAX_MAP_ITERS 500
#define OUTER_TOL 1e-11
#define TARGET_INNER_TOL 1e-12
#define START_INNER_TOL 1e-4

static inline uint64_t read_cntvct(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v));
    return v;
#else
    return 0;
#endif
}

static inline uint64_t read_cntfrq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1;
#endif
}

typedef struct {
    uint64_t magic;
    uint64_t N;
    uint64_t K;
    uint64_t G1;
    uint64_t G2;
    uint64_t G3;
    uint64_t G_cl;
    uint64_t flags;
} PpmlHeader;

/* One weighted projection sweep for a single FE dimension; returns max |group_mean|. */
static double weighted_sweep(
    double *restrict v,
    const double *restrict w,
    const uint32_t *restrict fe,
    uint64_t N,
    uint64_t G,
    double *restrict gsum,
    const double *restrict inv_w
) {
    memset(gsum, 0, G * sizeof(double));
    for (uint64_t i = 0; i < N; i++) {
        gsum[fe[i]] += w[i] * v[i];
    }
    double max_delta = 0.0;
    for (uint64_t g = 0; g < G; g++) {
        double mean = gsum[g] * inv_w[g];
        gsum[g] = mean;
        double a = fabs(mean);
        if (a > max_delta) max_delta = a;
    }
    for (uint64_t i = 0; i < N; i++) {
        v[i] -= gsum[fe[i]];
    }
    return max_delta;
}

/* One symmetric weighted MAP sweep:
 *   2-way: FE1 -> FE2 -> FE1
 *   3-way: FE1 -> FE2 -> FE3 -> FE2 -> FE1
 * Returns max |group_mean| across the sweep. */
static double sym_map_sweep(
    double *restrict v,
    const double *restrict w,
    const uint32_t *restrict fe1,
    const uint32_t *restrict fe2,
    const uint32_t *restrict fe3,
    uint64_t N,
    uint64_t G1,
    uint64_t G2,
    uint64_t G3,
    double *restrict gsum,
    const double *restrict inv_w1,
    const double *restrict inv_w2,
    const double *restrict inv_w3
) {
    double md = 0.0, d;
    d = weighted_sweep(v, w, fe1, N, G1, gsum, inv_w1);
    if (d > md) md = d;
    d = weighted_sweep(v, w, fe2, N, G2, gsum, inv_w2);
    if (d > md) md = d;
    if (G3 > 0) {
        d = weighted_sweep(v, w, fe3, N, G3, gsum, inv_w3);
        if (d > md) md = d;
        d = weighted_sweep(v, w, fe2, N, G2, gsum, inv_w2);
        if (d > md) md = d;
    }
    d = weighted_sweep(v, w, fe1, N, G1, gsum, inv_w1);
    if (d > md) md = d;
    return md;
}

/* Weighted symmetric Conjugate Gradient (CG) on (I - T) delta = T(v) - v,
 * where T = P1 P2 P1 (2-way) or T = P1 P2 P3 P2 P1 (3-way) is W-self-adjoint PSD.
 * Exact Correia (2016) accelerate(cg) equivalent. */
static uint64_t demean_column_cg(
    double *restrict v,
    const double *restrict w,
    const uint32_t *restrict fe1,
    const uint32_t *restrict fe2,
    const uint32_t *restrict fe3,
    uint64_t N,
    uint64_t G1,
    uint64_t G2,
    uint64_t G3,
    double *restrict gsum,
    const double *restrict inv_w1,
    const double *restrict inv_w2,
    const double *restrict inv_w3,
    double *restrict r,
    double *restrict p,
    double *restrict q,
    double tol
) {
    /* Initial sweep: q = T(v) */
    memcpy(q, v, N * sizeof(double));
    double md = sym_map_sweep(q, w, fe1, fe2, fe3, N, G1, G2, G3, gsum, inv_w1, inv_w2, inv_w3);
    uint64_t sweeps = 1;
    if (md < tol) {
        memcpy(v, q, N * sizeof(double));
        return sweeps;
    }

    double rs_old = 0.0;
    double v_norm2 = 0.0;
    for (uint64_t i = 0; i < N; i++) {
        double ri = q[i] - v[i];
        r[i] = ri;
        p[i] = ri;
        double wi = w[i];
        rs_old += wi * ri * ri;
        v_norm2 += wi * v[i] * v[i];
    }
    double tol2 = tol * tol * (v_norm2 + 1.0);
    if (rs_old <= tol2) {
        memcpy(v, q, N * sizeof(double));
        return sweeps;
    }

    for (uint64_t it = 0; it < MAX_MAP_ITERS; it++) {
        /* q = T(p), then q = p - T(p) = (I - T) p */
        memcpy(q, p, N * sizeof(double));
        sym_map_sweep(q, w, fe1, fe2, fe3, N, G1, G2, G3, gsum, inv_w1, inv_w2, inv_w3);
        sweeps++;

        double pq = 0.0;
        for (uint64_t i = 0; i < N; i++) {
            double qi = p[i] - q[i];
            q[i] = qi;
            pq += w[i] * p[i] * qi;
        }
        if (pq <= 1e-30 * rs_old) break;

        double alpha = rs_old / pq;
        double rs_new = 0.0;
        for (uint64_t i = 0; i < N; i++) {
            v[i] += alpha * p[i];
            double ri = r[i] - alpha * q[i];
            r[i] = ri;
            rs_new += w[i] * ri * ri;
        }

        if (rs_new <= tol2) {
            sym_map_sweep(v, w, fe1, fe2, fe3, N, G1, G2, G3, gsum, inv_w1, inv_w2, inv_w3);
            sweeps++;
            break;
        }

        double beta = rs_new / rs_old;
        for (uint64_t i = 0; i < N; i++) {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    return sweeps;
}

/* Partial-pivot Gauss-Jordan inversion: A (K x K) -> A_inv (K x K). */
static int gauss_jordan_inv(const double *A, double *A_inv, uint64_t K) {
    double aug[MAX_K * 2 * MAX_K];
    uint64_t W = 2 * K;
    for (uint64_t r = 0; r < K; r++) {
        for (uint64_t c = 0; c < K; c++) {
            aug[r * W + c] = A[r * K + c];
            aug[r * W + K + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    for (uint64_t col = 0; col < K; col++) {
        uint64_t piv = col;
        double maxv = fabs(aug[col * W + col]);
        for (uint64_t r = col + 1; r < K; r++) {
            double v = fabs(aug[r * W + col]);
            if (v > maxv) {
                maxv = v;
                piv = r;
            }
        }
        if (maxv < 1e-30) return -1;
        if (piv != col) {
            for (uint64_t j = 0; j < W; j++) {
                double tmp = aug[col * W + j];
                aug[col * W + j] = aug[piv * W + j];
                aug[piv * W + j] = tmp;
            }
        }
        double inv_p = 1.0 / aug[col * W + col];
        for (uint64_t j = 0; j < W; j++) {
            aug[col * W + j] *= inv_p;
        }
        for (uint64_t r = 0; r < K; r++) {
            if (r == col) continue;
            double f = aug[r * W + col];
            for (uint64_t j = 0; j < W; j++) {
                aug[r * W + j] -= f * aug[col * W + j];
            }
        }
    }
    for (uint64_t r = 0; r < K; r++) {
        for (uint64_t c = 0; c < K; c++) {
            A_inv[r * K + c] = aug[r * W + K + c];
        }
    }
    return 0;
}

static void sandwich_diag(
    const double *bread,
    const double *meat,
    double *out_se,
    uint64_t K,
    double scale
) {
    double tmp[MAX_K * MAX_K];
    for (uint64_t i = 0; i < K; i++) {
        for (uint64_t j = 0; j < K; j++) {
            double s = 0.0;
            for (uint64_t l = 0; l < K; l++) {
                s += bread[i * K + l] * meat[l * K + j];
            }
            tmp[i * K + j] = s;
        }
    }
    for (uint64_t k = 0; k < K; k++) {
        double s = 0.0;
        for (uint64_t l = 0; l < K; l++) {
            s += tmp[k * K + l] * bread[l * K + k];
        }
        out_se[k] = sqrt(fmax(0.0, scale * s));
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s <dataset.bin>\n", argv[0]);
        return 1;
    }

    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(PpmlHeader)) {
        close(fd);
        return 3;
    }
    size_t file_size = (size_t)st.st_size;
    void *mapped = mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED) return 3;

    const PpmlHeader *hdr = (const PpmlHeader *)mapped;
    if (hdr->magic != MAGIC_U64 || hdr->K == 0 || hdr->K > MAX_K) {
        munmap(mapped, file_size);
        return 4;
    }

    const uint64_t N = hdr->N;
    const uint64_t K = hdr->K;
    const uint64_t G1 = hdr->G1;
    const uint64_t G2 = hdr->G2;
    const uint64_t G3 = hdr->G3;
    const uint64_t G_cl = hdr->G_cl;

    const uint8_t *base = (const uint8_t *)mapped + sizeof(PpmlHeader);
    const double *in_y = (const double *)base;
    const double *in_X = in_y + N;
    const uint32_t *in_fe1 = (const uint32_t *)(in_X + K * N);
    const uint32_t *in_fe2 = in_fe1 + N;
    const uint32_t *in_fe3 = (G3 > 0) ? (in_fe2 + N) : NULL;
    const uint32_t *in_cl = (G3 > 0) ? (in_fe3 + N) : (in_fe2 + N);

    uint64_t t_start = read_cntvct();

    /* ---------------- Stage 1: Exact sep(fe) + Cascading Singletons ---------------- */
    uint8_t *active = (uint8_t *)malloc(N);
    memset(active, 1, N);

    uint32_t *cnt1 = (uint32_t *)calloc(G1, sizeof(uint32_t));
    uint32_t *cnt2 = (uint32_t *)calloc(G2, sizeof(uint32_t));
    uint32_t *cnt3 = (G3 > 0) ? (uint32_t *)calloc(G3, sizeof(uint32_t)) : NULL;
    double *sumy1 = (double *)calloc(G1, sizeof(double));
    double *sumy2 = (double *)calloc(G2, sizeof(double));
    double *sumy3 = (G3 > 0) ? (double *)calloc(G3, sizeof(double)) : NULL;

    uint64_t n_dropped_sep = 0;
    uint64_t n_dropped_sing = 0;

    for (;;) {
        memset(cnt1, 0, G1 * sizeof(uint32_t));
        memset(cnt2, 0, G2 * sizeof(uint32_t));
        memset(sumy1, 0, G1 * sizeof(double));
        memset(sumy2, 0, G2 * sizeof(double));
        if (G3 > 0) {
            memset(cnt3, 0, G3 * sizeof(uint32_t));
            memset(sumy3, 0, G3 * sizeof(double));
        }

        for (uint64_t i = 0; i < N; i++) {
            if (!active[i]) continue;
            double yi = in_y[i];
            uint32_t f1 = in_fe1[i];
            uint32_t f2 = in_fe2[i];
            cnt1[f1]++;
            sumy1[f1] += yi;
            cnt2[f2]++;
            sumy2[f2] += yi;
            if (G3 > 0) {
                uint32_t f3 = in_fe3[i];
                cnt3[f3]++;
                sumy3[f3] += yi;
            }
        }

        uint64_t dropped_pass = 0;
        for (uint64_t i = 0; i < N; i++) {
            if (!active[i]) continue;
            uint32_t f1 = in_fe1[i];
            uint32_t f2 = in_fe2[i];
            int sep = (sumy1[f1] == 0.0) || (sumy2[f2] == 0.0);
            int sing = (cnt1[f1] <= 1) || (cnt2[f2] <= 1);
            if (G3 > 0) {
                uint32_t f3 = in_fe3[i];
                if (sumy3[f3] == 0.0) sep = 1;
                if (cnt3[f3] <= 1) sing = 1;
            }
            if (sep) {
                active[i] = 0;
                n_dropped_sep++;
                dropped_pass++;
            } else if (sing) {
                active[i] = 0;
                n_dropped_sing++;
                dropped_pass++;
            }
        }
        if (dropped_pass == 0) break;
    }

    uint64_t N_eff = 0;
    for (uint64_t i = 0; i < N; i++) N_eff += active[i];
    if (N_eff == 0) return 6;
    uint64_t N_stride = (N_eff + 1ULL) & ~1ULL;

    /* Compact surviving rows */
    double *y_eff = (double *)malloc(N_stride * sizeof(double));
    double *X_eff = (double *)malloc(K * N_stride * sizeof(double));
    double *Z = (double *)malloc((K + 1) * N_stride * sizeof(double));
    uint32_t *fe1_eff = (uint32_t *)malloc(N_eff * sizeof(uint32_t));
    uint32_t *fe2_eff = (uint32_t *)malloc(N_eff * sizeof(uint32_t));
    uint32_t *fe3_eff = (G3 > 0) ? (uint32_t *)malloc(N_eff * sizeof(uint32_t)) : NULL;
    uint32_t *cl_eff = (uint32_t *)malloc(N_eff * sizeof(uint32_t));
    uint32_t *cnt_cl = (uint32_t *)calloc(G_cl, sizeof(uint32_t));

    double sum_y = 0.0;
    double sum_y_log_y = 0.0;
    double sum_lgamma_y1 = 0.0;
    uint64_t w_idx = 0;
    for (uint64_t i = 0; i < N; i++) {
        if (!active[i]) continue;
        double yi = in_y[i];
        y_eff[w_idx] = yi;
        sum_y += yi;
        if (yi > 0.0) {
            sum_y_log_y += yi * log(yi);
            sum_lgamma_y1 += lgamma(yi + 1.0);
        }
        fe1_eff[w_idx] = in_fe1[i];
        fe2_eff[w_idx] = in_fe2[i];
        if (G3 > 0) fe3_eff[w_idx] = in_fe3[i];
        uint32_t ci = in_cl[i];
        cl_eff[w_idx] = ci;
        cnt_cl[ci]++;
        w_idx++;
    }
    for (uint64_t k = 0; k < K; k++) {
        const double *src = in_X + k * N;
        double *dst = X_eff + k * N_stride;
        uint64_t idx = 0;
        for (uint64_t i = 0; i < N; i++) {
            if (!active[i]) continue;
            dst[idx++] = src[i];
        }
    }

    uint64_t G_cl_act = 0;
    for (uint64_t g = 0; g < G_cl; g++) {
        if (cnt_cl[g] > 0) G_cl_act++;
    }

    /* ---------------- Stage 2: IRLS Poisson PML ---------------- */
    double *mu = (double *)malloc(N_stride * sizeof(double));
    double *eta = (double *)malloc(N_stride * sizeof(double));
    double *z = (double *)malloc(N_stride * sizeof(double));
    double *z_last = (double *)calloc(N_stride, sizeof(double));
    double *v0 = (double *)malloc(N_stride * sizeof(double));
    double *d1 = (double *)malloc(N_stride * sizeof(double));
    double *q_cg = (double *)malloc(N_stride * sizeof(double));

    uint64_t G_max = G1 > G2 ? G1 : G2;
    if (G3 > G_max) G_max = G3;
    double *gsum = (double *)malloc(G_max * sizeof(double));
    double *inv_w1 = (double *)malloc(G1 * sizeof(double));
    double *inv_w2 = (double *)malloc(G2 * sizeof(double));
    double *inv_w3 = (G3 > 0) ? (double *)malloc(G3 * sizeof(double)) : NULL;

    double y_mean = sum_y / (double)N_eff;
    for (uint64_t i = 0; i < N_eff; i++) {
        double m = 0.5 * (y_eff[i] + y_mean);
        if (m < 1e-12) m = 1e-12;
        mu[i] = m;
        eta[i] = log(m);
    }

    double XtWX[MAX_K * MAX_K];
    double XtWX_inv[MAX_K * MAX_K];
    double XtWz[MAX_K];
    double beta[MAX_K];
    memset(beta, 0, sizeof(beta));

    double dev_old = 1e300;
    double deviance = 1e300;
    double inner_tol = START_INNER_TOL;
    uint64_t irls_iters = 0;
    uint64_t map_sweeps_total = 0;
    int polished = 0;

    for (uint64_t iter = 1; iter <= MAX_IRLS_ITERS; iter++) {
        irls_iters = iter;

        /* Precompute inverse FE weight sums inv_w_m[g] = 1 / sum_{i in g} mu[i] */
        memset(inv_w1, 0, G1 * sizeof(double));
        memset(inv_w2, 0, G2 * sizeof(double));
        if (G3 > 0) memset(inv_w3, 0, G3 * sizeof(double));
        for (uint64_t i = 0; i < N_eff; i++) {
            double wi = mu[i];
            inv_w1[fe1_eff[i]] += wi;
            inv_w2[fe2_eff[i]] += wi;
            if (G3 > 0) inv_w3[fe3_eff[i]] += wi;
        }
        for (uint64_t g = 0; g < G1; g++) inv_w1[g] = (inv_w1[g] > 0.0) ? (1.0 / inv_w1[g]) : 0.0;
        for (uint64_t g = 0; g < G2; g++) inv_w2[g] = (inv_w2[g] > 0.0) ? (1.0 / inv_w2[g]) : 0.0;
        for (uint64_t g = 0; g < G3; g++) inv_w3[g] = (inv_w3[g] > 0.0) ? (1.0 / inv_w3[g]) : 0.0;

        /* Working response z = eta - 1 + y/mu (or eta - 1 for y == 0) */
        for (uint64_t i = 0; i < N_eff; i++) {
            double yi = y_eff[i];
            z[i] = (yi > 0.0) ? (eta[i] - 1.0 + yi / mu[i]) : (eta[i] - 1.0);
        }

        /* Warm-start Z[0..K] */
        if (iter == 1) {
            memcpy(Z, z, N_eff * sizeof(double));
            for (uint64_t k = 0; k < K; k++) {
                memcpy(Z + (k + 1) * N_stride, X_eff + k * N_stride, N_eff * sizeof(double));
            }
        } else {
            for (uint64_t i = 0; i < N_eff; i++) {
                Z[i] += (z[i] - z_last[i]);
            }
        }

        /* Weighted symmetric Conjugate Gradient (CG) on all K + 1 columns */
        for (uint64_t c = 0; c <= K; c++) {
            map_sweeps_total += demean_column_cg(
                Z + c * N_stride,
                mu,
                fe1_eff,
                fe2_eff,
                fe3_eff,
                N_eff,
                G1,
                G2,
                G3,
                gsum,
                inv_w1,
                inv_w2,
                inv_w3,
                v0,
                d1,
                q_cg,
                inner_tol
            );
        }

        /* Weighted Gram matrix XtWX and XtWz */
        for (uint64_t a = 0; a < K; a++) {
            const double *xa = Z + (a + 1) * N_stride;
            double s_y = 0.0;
            for (uint64_t i = 0; i < N_eff; i++) {
                s_y += mu[i] * xa[i] * Z[i];
            }
            XtWz[a] = s_y;
            for (uint64_t b = a; b < K; b++) {
                const double *xb = Z + (b + 1) * N_stride;
                double s_ab = 0.0;
                for (uint64_t i = 0; i < N_eff; i++) {
                    s_ab += mu[i] * xa[i] * xb[i];
                }
                XtWX[a * K + b] = s_ab;
                XtWX[b * K + a] = s_ab;
            }
        }

        if (gauss_jordan_inv(XtWX, XtWX_inv, K) != 0) {
            fprintf(stderr, "ERROR: Singular XtWX at iter %llu\n", (unsigned long long)iter);
            return 7;
        }
        for (uint64_t a = 0; a < K; a++) {
            double s = 0.0;
            for (uint64_t b = 0; b < K; b++) {
                s += XtWX_inv[a * K + b] * XtWz[b];
            }
            beta[a] = s;
        }

        /* Update eta = z - resid, mu = exp(eta), and compute Poisson deviance */
        double sum_mu = 0.0;
        double sum_y_eta = 0.0;
        for (uint64_t i = 0; i < N_eff; i++) {
            double yhat = 0.0;
            for (uint64_t k = 0; k < K; k++) {
                yhat += Z[(k + 1) * N_stride + i] * beta[k];
            }
            double resid = Z[i] - yhat;
            double ei = z[i] - resid;
            if (ei > 500.0) ei = 500.0;
            if (ei < -500.0) ei = -500.0;
            eta[i] = ei;
            double mi = exp(ei);
            if (mi < 2.220446049250313e-14) mi = 2.220446049250313e-14;
            mu[i] = mi;
            z_last[i] = z[i];
            sum_mu += mi;
            double yi = y_eff[i];
            if (yi > 0.0) sum_y_eta += yi * ei;
        }

        deviance = 2.0 * (sum_mu - sum_y + sum_y_log_y - sum_y_eta);
        if (deviance < 0.0) deviance = 0.0;

        if (iter > 1) {
            double delta_dev = fabs(dev_old - deviance);
            double denom = fmin(deviance, dev_old);
            if (denom < 0.1) denom = 0.1;
            double eps = delta_dev / denom;

            double next_tol = fmax(TARGET_INNER_TOL, fmin(inner_tol, 0.1 * eps));
            if (eps < OUTER_TOL) {
                if (inner_tol <= TARGET_INNER_TOL && polished) {
                    break;
                }
                inner_tol = TARGET_INNER_TOL;
                polished = 1;
            } else {
                inner_tol = next_tol;
            }
        }
        dev_old = deviance;
    }

    /* ---------------- Stage 3: Final Polish for Exact VCE & Log-Likelihood ---------------- */
    /* Re-demean X under final mu weights at TARGET_INNER_TOL so bread & scores match ppmlhdfe */
    memset(inv_w1, 0, G1 * sizeof(double));
    memset(inv_w2, 0, G2 * sizeof(double));
    if (G3 > 0) memset(inv_w3, 0, G3 * sizeof(double));
    for (uint64_t i = 0; i < N_eff; i++) {
        double wi = mu[i];
        inv_w1[fe1_eff[i]] += wi;
        inv_w2[fe2_eff[i]] += wi;
        if (G3 > 0) inv_w3[fe3_eff[i]] += wi;
    }
    for (uint64_t g = 0; g < G1; g++) inv_w1[g] = (inv_w1[g] > 0.0) ? (1.0 / inv_w1[g]) : 0.0;
    for (uint64_t g = 0; g < G2; g++) inv_w2[g] = (inv_w2[g] > 0.0) ? (1.0 / inv_w2[g]) : 0.0;
    for (uint64_t g = 0; g < G3; g++) inv_w3[g] = (inv_w3[g] > 0.0) ? (1.0 / inv_w3[g]) : 0.0;

    for (uint64_t k = 0; k < K; k++) {
        map_sweeps_total += demean_column_cg(
            Z + (k + 1) * N_stride,
            mu,
            fe1_eff,
            fe2_eff,
            fe3_eff,
            N_eff,
            G1,
            G2,
            G3,
            gsum,
            inv_w1,
            inv_w2,
            inv_w3,
            v0,
            d1,
            q_cg,
            TARGET_INNER_TOL
        );
    }

    for (uint64_t a = 0; a < K; a++) {
        const double *xa = Z + (a + 1) * N_stride;
        for (uint64_t b = a; b < K; b++) {
            const double *xb = Z + (b + 1) * N_stride;
            double s = 0.0;
            for (uint64_t i = 0; i < N_eff; i++) {
                s += mu[i] * xa[i] * xb[i];
            }
            XtWX[a * K + b] = s;
            XtWX[b * K + a] = s;
        }
    }
    gauss_jordan_inv(XtWX, XtWX_inv, K);

    double meat_hc1[MAX_K * MAX_K];
    double meat_cl[MAX_K * MAX_K];
    memset(meat_hc1, 0, sizeof(meat_hc1));
    memset(meat_cl, 0, sizeof(meat_cl));
    double *U = (double *)calloc(G_cl * K, sizeof(double));

    double log_lik = -sum_lgamma_y1;
    double ex_tmp[MAX_K];

    for (uint64_t i = 0; i < N_eff; i++) {
        double yi = y_eff[i];
        double mi = mu[i];
        double ei = eta[i];
        if (yi > 0.0) {
            log_lik += yi * ei - mi;
        } else {
            log_lik -= mi;
        }
        double score = yi - mi;
        double *u_row = U + (uint64_t)cl_eff[i] * K;
        for (uint64_t k = 0; k < K; k++) {
            double s_k = score * Z[(k + 1) * N_stride + i];
            ex_tmp[k] = s_k;
            u_row[k] += s_k;
        }
        for (uint64_t a = 0; a < K; a++) {
            for (uint64_t b = a; b < K; b++) {
                meat_hc1[a * K + b] += ex_tmp[a] * ex_tmp[b];
            }
        }
    }
    for (uint64_t a = 0; a < K; a++) {
        for (uint64_t b = a + 1; b < K; b++) {
            meat_hc1[b * K + a] = meat_hc1[a * K + b];
        }
    }
    for (uint64_t g = 0; g < G_cl; g++) {
        const double *u_row = U + g * K;
        for (uint64_t a = 0; a < K; a++) {
            for (uint64_t b = a; b < K; b++) {
                meat_cl[a * K + b] += u_row[a] * u_row[b];
            }
        }
    }
    for (uint64_t a = 0; a < K; a++) {
        for (uint64_t b = a + 1; b < K; b++) {
            meat_cl[b * K + a] = meat_cl[a * K + b];
        }
    }

    double se_hc1[MAX_K], se_crv1[MAX_K];
    double scale_hc1 = (double)N_eff / (double)(N_eff - 1);
    double scale_cl = (double)G_cl_act / (double)(G_cl_act - 1);
    sandwich_diag(XtWX_inv, meat_hc1, se_hc1, K, scale_hc1);
    sandwich_diag(XtWX_inv, meat_cl, se_crv1, K, scale_cl);

    uint64_t t_end = read_cntvct();
    uint64_t freq = read_cntfrq();
    double compute_ms = (freq > 0) ? (1000.0 * (double)(t_end - t_start) / (double)freq) : 0.0;

    printf("N_INPUT=%llu\n", (unsigned long long)N);
    printf("N_USED=%llu\n", (unsigned long long)N_eff);
    printf("N_DROPPED=%llu\n", (unsigned long long)(N - N_eff));
    printf("N_DROPPED_SEP=%llu\n", (unsigned long long)n_dropped_sep);
    printf("N_DROPPED_SINGLETON=%llu\n", (unsigned long long)n_dropped_sing);
    printf("G_CL_ACTIVE=%llu\n", (unsigned long long)G_cl_act);
    printf("IRLS_ITERS=%llu\n", (unsigned long long)irls_iters);
    printf("MAP_SWEEPS=%llu\n", (unsigned long long)map_sweeps_total);
    printf("LOG_LIK=%.16e\n", log_lik);
    printf("DEVIANCE=%.16e\n", deviance);
    printf("COMPUTE_MS=%.16e\n", compute_ms);
    for (uint64_t k = 0; k < K; k++) {
        printf("BETA_%llu=%.16e\n", (unsigned long long)k, beta[k]);
    }
    for (uint64_t k = 0; k < K; k++) {
        printf("SE_CRV1_%llu=%.16e\n", (unsigned long long)k, se_crv1[k]);
    }
    for (uint64_t k = 0; k < K; k++) {
        printf("SE_HC1_%llu=%.16e\n", (unsigned long long)k, se_hc1[k]);
    }

    free(U);
    free(inv_w3);
    free(inv_w2);
    free(inv_w1);
    free(gsum);
    free(q_cg);
    free(d1);
    free(v0);
    free(z_last);
    free(z);
    free(eta);
    free(mu);
    free(cnt_cl);
    free(cl_eff);
    free(fe3_eff);
    free(fe2_eff);
    free(fe1_eff);
    free(Z);
    free(X_eff);
    free(y_eff);
    free(sumy3);
    free(sumy2);
    free(sumy1);
    free(cnt3);
    free(cnt2);
    free(cnt1);
    free(active);
    munmap(mapped, file_size);
    return 0;
}
