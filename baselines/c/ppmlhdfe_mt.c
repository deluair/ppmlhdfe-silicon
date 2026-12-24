/*
 * Multi-core pthreads C -O3 -mcpu=native baseline for ppmlhdfe-silicon.
 *
 * Parallelizes the K + 1 independent columns of Weighted Symmetric Conjugate Gradient (CG)
 * across POSIX threads on Apple Silicon's P-cores while running the exact same IRLS
 * algorithm as `baselines/c/ppmlhdfe.c` and `silicon/kernel_ppmlhdfe.py`.
 */

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_U64 0x313046484C4D5050ULL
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
    uint64_t magic, N, K, G1, G2, G3, G_cl, flags;
} PpmlHeader;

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
    for (uint64_t i = 0; i < N; i++) gsum[fe[i]] += w[i] * v[i];
    double max_delta = 0.0;
    for (uint64_t g = 0; g < G; g++) {
        double mean = gsum[g] * inv_w[g];
        gsum[g] = mean;
        double a = fabs(mean);
        if (a > max_delta) max_delta = a;
    }
    for (uint64_t i = 0; i < N; i++) v[i] -= gsum[fe[i]];
    return max_delta;
}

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

typedef struct {
    double *v;
    const double *w;
    const uint32_t *fe1, *fe2, *fe3;
    uint64_t N, G1, G2, G3;
    double *gsum;
    const double *inv_w1, *inv_w2, *inv_w3;
    double *r, *p, *q;
    double tol;
    uint64_t sweeps;
    int failed;
} CgTask;

static void *cg_worker(void *arg) {
    CgTask *t = (CgTask *)arg;
    double *v = t->v;
    const double *w = t->w;
    uint64_t N = t->N;
    double *r = t->r, *p = t->p, *q = t->q;
    t->failed = 0;

    memcpy(q, v, N * sizeof(double));
    double md = sym_map_sweep(q, w, t->fe1, t->fe2, t->fe3, N, t->G1, t->G2, t->G3,
                              t->gsum, t->inv_w1, t->inv_w2, t->inv_w3);
    uint64_t sweeps = 1;
    if (!isfinite(md)) {
        t->sweeps = sweeps;
        t->failed = 1;
        return NULL;
    }
    if (md < t->tol) {
        memcpy(v, q, N * sizeof(double));
        t->sweeps = sweeps;
        return NULL;
    }

    double rs_old = 0.0, v_norm2 = 0.0;
    for (uint64_t i = 0; i < N; i++) {
        double ri = q[i] - v[i];
        r[i] = ri;
        p[i] = ri;
        double wi = w[i];
        rs_old += wi * ri * ri;
        v_norm2 += wi * v[i] * v[i];
    }
    if (!isfinite(rs_old) || !isfinite(v_norm2)) {
        t->sweeps = sweeps;
        t->failed = 1;
        return NULL;
    }
    double tol2 = t->tol * t->tol * (v_norm2 + 1.0);
    if (rs_old <= tol2) {
        memcpy(v, q, N * sizeof(double));
        t->sweeps = sweeps;
        return NULL;
    }

    int converged = 0;
    for (uint64_t it = 0; it < MAX_MAP_ITERS; it++) {
        memcpy(q, p, N * sizeof(double));
        sym_map_sweep(q, w, t->fe1, t->fe2, t->fe3, N, t->G1, t->G2, t->G3,
                      t->gsum, t->inv_w1, t->inv_w2, t->inv_w3);
        sweeps++;
        double pq = 0.0;
        for (uint64_t i = 0; i < N; i++) {
            double qi = p[i] - q[i];
            q[i] = qi;
            pq += w[i] * p[i] * qi;
        }
        if (!isfinite(pq) || pq <= 1e-30 * rs_old) {
            t->failed = 1;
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
            t->failed = 1;
            break;
        }
        if (rs_new <= tol2) {
            sym_map_sweep(v, w, t->fe1, t->fe2, t->fe3, N, t->G1, t->G2, t->G3,
                          t->gsum, t->inv_w1, t->inv_w2, t->inv_w3);
            sweeps++;
            converged = 1;
            break;
        }
        double beta = rs_new / rs_old;
        for (uint64_t i = 0; i < N; i++) p[i] = r[i] + beta * p[i];
        rs_old = rs_new;
    }
    if (!converged) t->failed = 1;
    t->sweeps = sweeps;
    return NULL;
}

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
            if (v > maxv) { maxv = v; piv = r; }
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
        for (uint64_t j = 0; j < W; j++) aug[col * W + j] *= inv_p;
        for (uint64_t r = 0; r < K; r++) {
            if (r == col) continue;
            double f = aug[r * W + col];
            for (uint64_t j = 0; j < W; j++) aug[r * W + j] -= f * aug[col * W + j];
        }
    }
    for (uint64_t r = 0; r < K; r++)
        for (uint64_t c = 0; c < K; c++) {
            double outv = aug[r * W + K + c];
            if (!isfinite(outv)) return -1;
            A_inv[r * K + c] = outv;
        }
    return 0;
}

static int sandwich_diag(const double *bread, const double *meat, double *out_se, uint64_t K, double scale) {
    double tmp[MAX_K * MAX_K];
    for (uint64_t i = 0; i < K; i++)
        for (uint64_t j = 0; j < K; j++) {
            double s = 0.0;
            for (uint64_t l = 0; l < K; l++) s += bread[i * K + l] * meat[l * K + j];
            if (!isfinite(s)) return -1;
            tmp[i * K + j] = s;
        }
    for (uint64_t k = 0; k < K; k++) {
        double s = 0.0;
        for (uint64_t l = 0; l < K; l++) s += tmp[k * K + l] * bread[l * K + k];
        double var_k = scale * s;
        if (!isfinite(var_k)) return -1;
        out_se[k] = sqrt(fmax(0.0, var_k));
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;
    int fd = open(argv[1], O_RDONLY);
    if (fd < 0) return 2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(PpmlHeader)) { close(fd); return 3; }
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

    const uint64_t N = hdr->N, K = hdr->K, G1 = hdr->G1, G2 = hdr->G2, G3 = hdr->G3, G_cl = hdr->G_cl;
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
    uint64_t n_cols = K + 1;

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
    double *inv_w1 = (double *)malloc(G1 * sizeof(double));
    double *inv_w2 = (double *)malloc(G2 * sizeof(double));
    double *inv_w3 = (G3 > 0) ? (double *)malloc(G3 * sizeof(double)) : NULL;
    double *thr_gsum = (double *)malloc(n_cols * G_max * sizeof(double));
    double *thr_r = (double *)malloc(n_cols * N_pad * sizeof(double));
    double *thr_p = (double *)malloc(n_cols * N_pad * sizeof(double));
    double *thr_q = (double *)malloc(n_cols * N_pad * sizeof(double));
    double *U = (double *)malloc(G_cl * K * sizeof(double));

    if (!active || !cnt1 || !cnt2 || (G3 > 0 && !cnt3) || !sumy1 || !sumy2 ||
        (G3 > 0 && !sumy3) || !y_eff || !X_eff || !Z || !fe1_eff || !fe2_eff ||
        (G3 > 0 && !fe3_eff) || !cl_eff || !cnt_cl || !mu || !eta || !z || !z_last ||
        !inv_w1 || !inv_w2 || (G3 > 0 && !inv_w3) || !thr_gsum || !thr_r || !thr_p ||
        !thr_q || !U) {
        munmap(mapped, file_size);
        return 5;
    }

    uint64_t t_start = read_cntvct();

    memset(active, 1, N);

    uint64_t n_dropped_sep = 0, n_dropped_sing = 0;
    for (;;) {
        memset(cnt1, 0, G1 * sizeof(uint32_t));
        memset(cnt2, 0, G2 * sizeof(uint32_t));
        memset(sumy1, 0, G1 * sizeof(double));
        memset(sumy2, 0, G2 * sizeof(double));
        if (G3 > 0) { memset(cnt3, 0, G3 * sizeof(uint32_t)); memset(sumy3, 0, G3 * sizeof(double)); }
        for (uint64_t i = 0; i < N; i++) {
            if (!active[i]) continue;
            double yi = in_y[i];
            cnt1[in_fe1[i]]++; sumy1[in_fe1[i]] += yi;
            cnt2[in_fe2[i]]++; sumy2[in_fe2[i]] += yi;
            if (G3 > 0) { cnt3[in_fe3[i]]++; sumy3[in_fe3[i]] += yi; }
        }
        uint64_t dropped = 0;
        for (uint64_t i = 0; i < N; i++) {
            if (!active[i]) continue;
            int sep = (sumy1[in_fe1[i]] == 0.0) || (sumy2[in_fe2[i]] == 0.0);
            int sing = (cnt1[in_fe1[i]] <= 1) || (cnt2[in_fe2[i]] <= 1);
            if (G3 > 0) {
                if (sumy3[in_fe3[i]] == 0.0) sep = 1;
                if (cnt3[in_fe3[i]] <= 1) sing = 1;
            }
            if (sep) { active[i] = 0; n_dropped_sep++; dropped++; }
            else if (sing) { active[i] = 0; n_dropped_sing++; dropped++; }
        }
        if (dropped == 0) break;
    }

    uint64_t N_eff = 0;
    for (uint64_t i = 0; i < N; i++) N_eff += active[i];
    if (N_eff <= 1) {
        fprintf(stderr, "ERROR: Insufficient active observations (N_eff=%llu)\n",
                (unsigned long long)N_eff);
        return 6;
    }
    uint64_t N_stride = (N_eff + 1ULL) & ~1ULL;
    memset(cnt_cl, 0, G_cl * sizeof(uint32_t));

    double sum_y = 0.0, sum_y_log_y = 0.0, sum_lgamma_y1 = 0.0;
    uint64_t w_idx = 0;
    for (uint64_t i = 0; i < N; i++) {
        if (!active[i]) continue;
        double yi = in_y[i];
        y_eff[w_idx] = yi;
        sum_y += yi;
        if (yi > 0.0) { sum_y_log_y += yi * log(yi); sum_lgamma_y1 += lgamma(yi + 1.0); }
        fe1_eff[w_idx] = in_fe1[i];
        fe2_eff[w_idx] = in_fe2[i];
        if (G3 > 0) fe3_eff[w_idx] = in_fe3[i];
        cl_eff[w_idx] = in_cl[i];
        cnt_cl[in_cl[i]]++;
        w_idx++;
    }
    for (uint64_t k = 0; k < K; k++) {
        const double *src = in_X + k * N;
        double *dst = X_eff + k * N_stride;
        uint64_t idx = 0;
        for (uint64_t i = 0; i < N; i++) if (active[i]) dst[idx++] = src[i];
    }
    uint64_t G_cl_act = 0;
    for (uint64_t g = 0; g < G_cl; g++) if (cnt_cl[g] > 0) G_cl_act++;
    if (G_cl_act <= 1) {
        fprintf(stderr, "ERROR: Single or zero active clusters (G_cl_act=%llu)\n",
                (unsigned long long)G_cl_act);
        return 8;
    }

    memset(z_last, 0, N_stride * sizeof(double));
    CgTask tasks[MAX_K + 1];
    pthread_t tids[MAX_K + 1];

    double y_mean = sum_y / (double)N_eff;
    for (uint64_t i = 0; i < N_eff; i++) {
        double m = 0.5 * (y_eff[i] + y_mean);
        if (m < 1e-12) m = 1e-12;
        mu[i] = m;
        eta[i] = log(m);
    }

    double XtWX[MAX_K * MAX_K], XtWX_inv[MAX_K * MAX_K], XtWz[MAX_K], beta[MAX_K];
    memset(beta, 0, sizeof(beta));

    double dev_old = 1e300, deviance = 1e300, inner_tol = START_INNER_TOL;
    uint64_t irls_iters = 0, map_sweeps_total = 0;
    int polished = 0, irls_converged = 0, any_cg_failed = 0;
    uint64_t eta_clamped_count = 0;

    for (uint64_t iter = 1; iter <= MAX_IRLS_ITERS; iter++) {
        irls_iters = iter;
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

        for (uint64_t i = 0; i < N_eff; i++) {
            double yi = y_eff[i];
            z[i] = (yi > 0.0) ? (eta[i] - 1.0 + yi / mu[i]) : (eta[i] - 1.0);
        }
        if (iter == 1) {
            memcpy(Z, z, N_eff * sizeof(double));
            for (uint64_t k = 0; k < K; k++) memcpy(Z + (k + 1) * N_stride, X_eff + k * N_stride, N_eff * sizeof(double));
        } else {
            for (uint64_t i = 0; i < N_eff; i++) Z[i] += (z[i] - z_last[i]);
        }

        for (uint64_t c = 0; c < n_cols; c++) {
            tasks[c] = (CgTask){
                .v = Z + c * N_stride, .w = mu,
                .fe1 = fe1_eff, .fe2 = fe2_eff, .fe3 = fe3_eff,
                .N = N_eff, .G1 = G1, .G2 = G2, .G3 = G3,
                .gsum = thr_gsum + c * G_max,
                .inv_w1 = inv_w1, .inv_w2 = inv_w2, .inv_w3 = inv_w3,
                .r = thr_r + c * N_pad, .p = thr_p + c * N_pad, .q = thr_q + c * N_pad,
                .tol = inner_tol, .sweeps = 0, .failed = 0
            };
        }
        for (uint64_t c = 1; c < n_cols; c++) pthread_create(&tids[c], NULL, cg_worker, &tasks[c]);
        cg_worker(&tasks[0]);
        for (uint64_t c = 1; c < n_cols; c++) pthread_join(tids[c], NULL);
        for (uint64_t c = 0; c < n_cols; c++) {
            map_sweeps_total += tasks[c].sweeps;
            if (tasks[c].failed) any_cg_failed = 1;
        }

        for (uint64_t a = 0; a < K; a++) {
            const double *xa = Z + (a + 1) * N_stride;
            double s_y = 0.0;
            for (uint64_t i = 0; i < N_eff; i++) s_y += mu[i] * xa[i] * Z[i];
            XtWz[a] = s_y;
            for (uint64_t b = a; b < K; b++) {
                const double *xb = Z + (b + 1) * N_stride;
                double s_ab = 0.0;
                for (uint64_t i = 0; i < N_eff; i++) s_ab += mu[i] * xa[i] * xb[i];
                XtWX[a * K + b] = s_ab;
                XtWX[b * K + a] = s_ab;
            }
        }
        if (gauss_jordan_inv(XtWX, XtWX_inv, K) != 0) return 7;
        for (uint64_t a = 0; a < K; a++) {
            double s = 0.0;
            for (uint64_t b = 0; b < K; b++) s += XtWX_inv[a * K + b] * XtWz[b];
            if (!isfinite(s)) return 9;
            beta[a] = s;
        }

        double sum_mu = 0.0, sum_y_eta = 0.0;
        for (uint64_t i = 0; i < N_eff; i++) {
            double yhat = 0.0;
            for (uint64_t k = 0; k < K; k++) yhat += Z[(k + 1) * N_stride + i] * beta[k];
            double ei = z[i] - (Z[i] - yhat);
            if (!isfinite(ei)) return 9;
            if (ei > 500.0) { ei = 500.0; eta_clamped_count++; }
            if (ei < -500.0) { ei = -500.0; eta_clamped_count++; }
            eta[i] = ei;
            double mi = exp(ei);
            if (mi < 2.220446049250313e-14) mi = 2.220446049250313e-14;
            mu[i] = mi;
            z_last[i] = z[i];
            sum_mu += mi;
            if (y_eff[i] > 0.0) sum_y_eta += y_eff[i] * ei;
        }

        deviance = 2.0 * (sum_mu - sum_y + sum_y_log_y - sum_y_eta);
        if (!isfinite(deviance)) return 9;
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
        tasks[k] = (CgTask){
            .v = Z + (k + 1) * N_stride, .w = mu,
            .fe1 = fe1_eff, .fe2 = fe2_eff, .fe3 = fe3_eff,
            .N = N_eff, .G1 = G1, .G2 = G2, .G3 = G3,
            .gsum = thr_gsum + k * G_max,
            .inv_w1 = inv_w1, .inv_w2 = inv_w2, .inv_w3 = inv_w3,
            .r = thr_r + k * N_pad, .p = thr_p + k * N_pad, .q = thr_q + k * N_pad,
            .tol = TARGET_INNER_TOL, .sweeps = 0, .failed = 0
        };
    }
    for (uint64_t k = 1; k < K; k++) pthread_create(&tids[k], NULL, cg_worker, &tasks[k]);
    cg_worker(&tasks[0]);
    for (uint64_t k = 1; k < K; k++) pthread_join(tids[k], NULL);
    for (uint64_t k = 0; k < K; k++) {
        map_sweeps_total += tasks[k].sweeps;
        if (tasks[k].failed) any_cg_failed = 1;
    }

    for (uint64_t a = 0; a < K; a++) {
        const double *xa = Z + (a + 1) * N_stride;
        for (uint64_t b = a; b < K; b++) {
            const double *xb = Z + (b + 1) * N_stride;
            double s = 0.0;
            for (uint64_t i = 0; i < N_eff; i++) s += mu[i] * xa[i] * xb[i];
            XtWX[a * K + b] = s;
            XtWX[b * K + a] = s;
        }
    }
    if (gauss_jordan_inv(XtWX, XtWX_inv, K) != 0) {
        fprintf(stderr, "ERROR: Singular final XtWX bread matrix\n");
        return 7;
    }

    double meat_hc1[MAX_K * MAX_K], meat_cl[MAX_K * MAX_K];
    memset(meat_hc1, 0, sizeof(meat_hc1));
    memset(meat_cl, 0, sizeof(meat_cl));
    memset(U, 0, G_cl * K * sizeof(double));
    double log_lik = -sum_lgamma_y1, ex_tmp[MAX_K];

    for (uint64_t i = 0; i < N_eff; i++) {
        double yi = y_eff[i], mi = mu[i], ei = eta[i];
        log_lik += (yi > 0.0) ? (yi * ei - mi) : (-mi);
        double score = yi - mi;
        double *u_row = U + (uint64_t)cl_eff[i] * K;
        for (uint64_t k = 0; k < K; k++) {
            double s_k = score * Z[(k + 1) * N_stride + i];
            ex_tmp[k] = s_k;
            u_row[k] += s_k;
        }
        for (uint64_t a = 0; a < K; a++)
            for (uint64_t b = a; b < K; b++)
                meat_hc1[a * K + b] += ex_tmp[a] * ex_tmp[b];
    }
    for (uint64_t a = 0; a < K; a++)
        for (uint64_t b = a + 1; b < K; b++)
            meat_hc1[b * K + a] = meat_hc1[a * K + b];
    for (uint64_t g = 0; g < G_cl; g++) {
        const double *u_row = U + g * K;
        for (uint64_t a = 0; a < K; a++)
            for (uint64_t b = a; b < K; b++)
                meat_cl[a * K + b] += u_row[a] * u_row[b];
    }
    for (uint64_t a = 0; a < K; a++)
        for (uint64_t b = a + 1; b < K; b++)
            meat_cl[b * K + a] = meat_cl[a * K + b];

    double se_hc1[MAX_K], se_crv1[MAX_K];
    if (sandwich_diag(XtWX_inv, meat_hc1, se_hc1, K, (double)N_eff / (double)(N_eff - 1)) != 0 ||
        sandwich_diag(XtWX_inv, meat_cl, se_crv1, K, (double)G_cl_act / (double)(G_cl_act - 1)) != 0 ||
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
    for (uint64_t k = 0; k < K; k++) printf("BETA_%llu=%.16e\n", (unsigned long long)k, beta[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_CRV1_%llu=%.16e\n", (unsigned long long)k, se_crv1[k]);
    for (uint64_t k = 0; k < K; k++) printf("SE_HC1_%llu=%.16e\n", (unsigned long long)k, se_hc1[k]);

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

    free(U); free(thr_q); free(thr_p); free(thr_r); free(thr_gsum);
    free(inv_w3); free(inv_w2); free(inv_w1);
    free(z_last); free(z); free(eta); free(mu);
    free(cnt_cl); free(cl_eff); free(fe3_eff); free(fe2_eff); free(fe1_eff);
    free(Z); free(X_eff); free(y_eff);
    free(sumy3); free(sumy2); free(sumy1); free(cnt3); free(cnt2); free(cnt1); free(active);
    munmap(mapped, file_size);
    return exit_code;
}
