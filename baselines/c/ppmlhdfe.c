/*
 * Matched C -O3 -mcpu=native reference baseline for ppmlhdfe-silicon.
 *
 * Implements the exact same Correia, Guimaraes & Zylkin (2020) weighted 2-way & 3-way
 * structural gravity PPML-HDFE algorithm as `silicon/kernel_ppmlhdfe.py`:
 *   1. Exact iterative sep(fe) all-zero cell pruning + cascading singleton dropping
 *   2. IRLS Poisson PML with warm-started Z, loose-to-tight inner tolerance,
 *      and weighted symmetric Conjugate Gradient (`accelerate(cg)`)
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
#define MAX_DIM (1ULL << 28)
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
    double tol,
    int *cg_failed
) {
    /* Initial sweep: q = T(v) */
    memcpy(q, v, N * sizeof(double));
    double md = sym_map_sweep(q, w, fe1, fe2, fe3, N, G1, G2, G3, gsum, inv_w1, inv_w2, inv_w3);
    uint64_t sweeps = 1;
    if (!isfinite(md)) {
        *cg_failed = 1;
        return sweeps;
    }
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
    if (!isfinite(rs_old) || !isfinite(v_norm2)) {
        *cg_failed = 1;
        return sweeps;
    }
    double tol2 = tol * tol * (v_norm2 + 1.0);
    if (rs_old <= tol2) {
        memcpy(v, q, N * sizeof(double));
        return sweeps;
    }

    int converged = 0;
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
        if (!isfinite(pq) || pq <= 1e-30 * rs_old) {
            *cg_failed = 1;
            break;
        }

        double alpha = rs_old / pq;
        double rs_new = 0.0;
        for (uint64_t i = 0; i < N; i++) {
            v[i] += alpha * p[i];
            double ri = r[i] - alpha * q[i];
            r[i] = ri;
            rs_new += w[i] * ri * ri;
        }
        if (!isfinite(rs_new)) {
            *cg_failed = 1;
            break;
        }

        if (rs_new <= tol2) {
            sym_map_sweep(v, w, fe1, fe2, fe3, N, G1, G2, G3, gsum, inv_w1, inv_w2, inv_w3);
            sweeps++;
            converged = 1;
            break;
        }

        double beta = rs_new / rs_old;
        for (uint64_t i = 0; i < N; i++) {
            p[i] = r[i] + beta * p[i];
        }
        rs_old = rs_new;
    }
    if (!converged) *cg_failed = 1;
    return sweeps;
}

/* Partial-pivot Gauss-Jordan inversion with scale-aware singularity check: A (K x K) -> A_inv. */
static int gauss_jordan_inv(const double *A, double *A_inv, uint64_t K) {
    double aug[MAX_K * 2 * MAX_K];
    uint64_t W = 2 * K;
    double mat_scale = 0.0;
    for (uint64_t r = 0; r < K; r++) {
        for (uint64_t c = 0; c < K; c++) {
            double val = A[r * K + c];
            if (!isfinite(val)) return -1;
            double av = fabs(val);
            if (av > mat_scale) mat_scale = av;
            aug[r * W + c] = val;
            aug[r * W + K + c] = (r == c) ? 1.0 : 0.0;
        }
    }
    if (!isfinite(mat_scale) || mat_scale <= 0.0) return -1;
    double piv_tol = fmax(1e-30, 1e-12 * mat_scale);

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
        if (!isfinite(maxv) || maxv < piv_tol) return -1;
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
            double outv = aug[r * W + K + c];
            if (!isfinite(outv)) return -1;
            A_inv[r * K + c] = outv;
        }
    }
    return 0;
}

static int sandwich_diag(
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
            if (!isfinite(s)) return -1;
            tmp[i * K + j] = s;
        }
    }
    for (uint64_t k = 0; k < K; k++) {
        double s = 0.0;
        for (uint64_t l = 0; l < K; l++) {
            s += tmp[k * K + l] * bread[l * K + k];
        }
        double var_k = scale * s;
        if (!isfinite(var_k)) return -1;
        out_se[k] = sqrt(fmax(0.0, var_k));
    }
    return 0;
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
    if (hdr->magic != MAGIC_U64 || hdr->N == 0 || hdr->K == 0 || hdr->K > MAX_K ||
        hdr->G1 == 0 || hdr->G2 == 0 || hdr->G_cl == 0 ||
        hdr->N > MAX_DIM || hdr->G1 > MAX_DIM || hdr->G2 > MAX_DIM ||
        hdr->G3 > MAX_DIM || hdr->G_cl > MAX_DIM) {
        munmap(mapped, file_size);
        return 4;
    }

    const uint64_t N = hdr->N;
    const uint64_t K = hdr->K;
    const uint64_t G1 = hdr->G1;
    const uint64_t G2 = hdr->G2;
    const uint64_t G3 = hdr->G3;
    const uint64_t G_cl = hdr->G_cl;

    uint64_t n_u32_cols = (G3 > 0) ? 4ULL : 3ULL;
    uint64_t expected_size =
        sizeof(PpmlHeader) + (K + 1ULL) * N * sizeof(double) + n_u32_cols * N * sizeof(uint32_t);
    if ((uint64_t)file_size < expected_size) {
        fprintf(stderr, "ERROR: File truncated (%zu < %llu bytes)\n",
                file_size, (unsigned long long)expected_size);
        munmap(mapped, file_size);
        return 3;
    }

    const uint8_t *base = (const uint8_t *)mapped + sizeof(PpmlHeader);
    const double *in_y = (const double *)base;
    const double *in_X = in_y + N;
    const uint32_t *in_fe1 = (const uint32_t *)(in_X + K * N);
    const uint32_t *in_fe2 = in_fe1 + N;
    const uint32_t *in_fe3 = (G3 > 0) ? (in_fe2 + N) : NULL;
    const uint32_t *in_cl = (G3 > 0) ? (in_fe3 + N) : (in_fe2 + N);

    /* Validate all outcomes, covariates, FE indices, and cluster indices before compute */
    for (uint64_t i = 0; i < N; i++) {
        if (!isfinite(in_y[i]) || in_y[i] < 0.0 ||
            in_fe1[i] >= G1 || in_fe2[i] >= G2 ||
            (G3 > 0 && in_fe3[i] >= G3) || in_cl[i] >= G_cl) {
            fprintf(stderr, "ERROR: Invalid input data or out-of-bounds index at row %llu\n",
                    (unsigned long long)i);
            munmap(mapped, file_size);
            return 4;
        }
    }
    for (uint64_t idx = 0; idx < K * N; idx++) {
        if (!isfinite(in_X[idx])) {
            fprintf(stderr, "ERROR: Non-finite covariate value\n");
            munmap(mapped, file_size);
            return 4;
        }
    }

    /* Pre-allocate all workspaces BEFORE compute timer (matches ARM64 Stage 0 boundary) */
    uint64_t N_pad = (N + 1ULL) & ~1ULL;
    uint64_t G_max = G1 > G2 ? G1 : G2;
    if (G3 > G_max) G_max = G3;

    uint8_t *active = (uint8_t *)malloc(N);
    uint32_t *cnt1 = (uint32_t *)malloc(G1 * sizeof(uint32_t));
    uint32_t *cnt2 = (uint32_t *)malloc(G2 * sizeof(uint32_t));
    uint32_t *cnt3 = (G3 > 0) ? (uint32_t *)malloc(G3 * sizeof(uint32_t)) : NULL;
    double *sumy1 = (double *)malloc(G1 * sizeof(double));
    double *sumy2 = (double *)malloc(G2 * sizeof(double));
    double *sumy3 = (G3 > 0) ? (double *)malloc(G3 * sizeof(double)) : NULL;
    double *y_eff = (double *)malloc(N_pad * sizeof(double));
    double *X_eff = (double *)malloc(K * N_pad * sizeof(double));
    double *Z = (double *)malloc((K + 1) * N_pad * sizeof(double));
    uint32_t *fe1_eff = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *fe2_eff = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *fe3_eff = (G3 > 0) ? (uint32_t *)malloc(N * sizeof(uint32_t)) : NULL;
    uint32_t *cl_eff = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *cnt_cl = (uint32_t *)malloc(G_cl * sizeof(uint32_t));
    double *mu = (double *)malloc(N_pad * sizeof(double));
    double *eta = (double *)malloc(N_pad * sizeof(double));
    double *z = (double *)malloc(N_pad * sizeof(double));
    double *z_last = (double *)malloc(N_pad * sizeof(double));
    double *v0 = (double *)malloc(N_pad * sizeof(double));
    double *d1 = (double *)malloc(N_pad * sizeof(double));
    double *q_cg = (double *)malloc(N_pad * sizeof(double));
    double *gsum = (double *)malloc(G_max * sizeof(double));
    double *inv_w1 = (double *)malloc(G1 * sizeof(double));
    double *inv_w2 = (double *)malloc(G2 * sizeof(double));
    double *inv_w3 = (G3 > 0) ? (double *)malloc(G3 * sizeof(double)) : NULL;
    double *U = (double *)malloc(G_cl * K * sizeof(double));

    if (!active || !cnt1 || !cnt2 || (G3 > 0 && !cnt3) || !sumy1 || !sumy2 ||
        (G3 > 0 && !sumy3) || !y_eff || !X_eff || !Z || !fe1_eff || !fe2_eff ||
        (G3 > 0 && !fe3_eff) || !cl_eff || !cnt_cl || !mu || !eta || !z || !z_last ||
        !v0 || !d1 || !q_cg || !gsum || !inv_w1 || !inv_w2 || (G3 > 0 && !inv_w3) || !U) {
        munmap(mapped, file_size);
        return 5;
    }

    uint64_t t_start = read_cntvct();

    /* ---------------- Stage 1: Exact sep(fe) + Cascading Singletons ---------------- */
    memset(active, 1, N);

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
    if (N_eff <= 1) {
        fprintf(stderr, "ERROR: Insufficient active observations (N_eff=%llu)\n",
                (unsigned long long)N_eff);
        return 6;
    }
    uint64_t N_stride = (N_eff + 1ULL) & ~1ULL;

    /* Compact surviving rows into pre-allocated buffers */
    memset(cnt_cl, 0, G_cl * sizeof(uint32_t));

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
    if (G_cl_act <= 1) {
        fprintf(stderr, "ERROR: Single or zero active clusters (G_cl_act=%llu)\n",
                (unsigned long long)G_cl_act);
        return 8;
    }

    /* ---------------- Stage 2: IRLS Poisson PML ---------------- */
    memset(z_last, 0, N_stride * sizeof(double));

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
    int irls_converged = 0;
    int any_cg_failed = 0;
    uint64_t eta_clamped_count = 0;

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
            int cg_fail = 0;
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
                inner_tol,
                &cg_fail
            );
            if (cg_fail) any_cg_failed = 1;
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
            if (!isfinite(s)) {
                fprintf(stderr, "ERROR: Non-finite beta at iter %llu\n", (unsigned long long)iter);
                return 9;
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
            if (!isfinite(ei)) {
                fprintf(stderr, "ERROR: Non-finite eta at iter %llu\n", (unsigned long long)iter);
                return 9;
            }
            if (ei > 500.0) {
                ei = 500.0;
                eta_clamped_count++;
            }
            if (ei < -500.0) {
                ei = -500.0;
                eta_clamped_count++;
            }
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
        if (!isfinite(deviance)) {
            fprintf(stderr, "ERROR: Non-finite deviance at iter %llu\n", (unsigned long long)iter);
            return 9;
        }
        if (deviance < 0.0) deviance = 0.0;

        if (iter > 1) {
            double delta_dev = fabs(dev_old - deviance);
            double denom = fmin(deviance, dev_old);
            if (denom < 0.1) denom = 0.1;
            double eps = delta_dev / denom;

            double next_tol = fmax(TARGET_INNER_TOL, fmin(inner_tol, 0.1 * eps));
            if (eps < OUTER_TOL) {
                if (inner_tol <= TARGET_INNER_TOL && polished) {
                    irls_converged = 1;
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
        int cg_fail = 0;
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
            TARGET_INNER_TOL,
            &cg_fail
        );
        if (cg_fail) any_cg_failed = 1;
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
    if (gauss_jordan_inv(XtWX, XtWX_inv, K) != 0) {
        fprintf(stderr, "ERROR: Singular final XtWX bread matrix\n");
        return 7;
    }

    double meat_hc1[MAX_K * MAX_K];
    double meat_cl[MAX_K * MAX_K];
    memset(meat_hc1, 0, sizeof(meat_hc1));
    memset(meat_cl, 0, sizeof(meat_cl));
    memset(U, 0, G_cl * K * sizeof(double));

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
    if (sandwich_diag(XtWX_inv, meat_hc1, se_hc1, K, scale_hc1) != 0 ||
        sandwich_diag(XtWX_inv, meat_cl, se_crv1, K, scale_cl) != 0 ||
        !isfinite(log_lik) || !isfinite(deviance)) {
        fprintf(stderr, "ERROR: Non-finite variance or likelihood output\n");
        return 9;
    }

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
    printf("CONVERGED=%d\n", irls_converged);
    printf("CG_FAILED=%d\n", any_cg_failed);
    printf("ETA_CLAMPED=%llu\n", (unsigned long long)eta_clamped_count);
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

    int exit_code = 0;
    if (!irls_converged || any_cg_failed) {
        fprintf(stderr, "WARNING: Non-convergence (CONVERGED=%d, CG_FAILED=%d)\n",
                irls_converged, any_cg_failed);
        exit_code = 9;
    } else if (eta_clamped_count > 0) {
        fprintf(stderr, "WARNING: Linear predictor hit [-500, 500] clamp (%llu times; possible regressor-driven separation)\n",
                (unsigned long long)eta_clamped_count);
        exit_code = 10;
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
    return exit_code;
}
