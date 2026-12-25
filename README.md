<div align="center">

# ppmlhdfe-silicon

**Structural Gravity PPML-HDFE (`ppmlhdfe` — Correia, Guimarães & Zylkin 2020) in Pure Raw ARM64 + NEON Machine Code — Zero Compiler, Zero `libc`/`libm` Calls, `16.25 KiB`**

[![Architecture](https://img.shields.io/badge/ISA-Apple%20Silicon%20ARM64%20%2B%20NEON-0F6B5E?style=flat-square)](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
[![Binary Size](https://img.shields.io/badge/Executable-16.25%20KiB%20(2%2C472%20instrs)-C78B2B?style=flat-square)](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
[![Stata Parity](https://img.shields.io/badge/StataNow%20ppmlhdfe%202.3.3-betas%20%3C%203e--13%20%7C%20SEs%20%3C%204e--9-1E2924?style=flat-square)](#3-17-digit-verification-against-live-statanow-se-ppmlhdfe-233)
[![Speedup](https://img.shields.io/badge/vs.%20StataNow%20SE-9.0%C3%97%E2%80%9356.8%C3%97%20Wall%20%7C%208.9%C3%97%E2%80%93125.5%C3%97%20Comp-B84A39?style=flat-square)](#1-headline-benchmarks-apple-m4-vs-statanow-se--apple-m5-5-way)
[![License: MIT](https://img.shields.io/badge/License-MIT-4C6A78?style=flat-square)](LICENSE)

![ppmlhdfe-silicon](assets/header.jpg)

</div>

**`ppmlhdfe-silicon` compiles structural gravity's workhorse estimator—weighted 2-way and 3-way Poisson Pseudo-Maximum Likelihood with High-Dimensional Fixed Effects (`ppmlhdfe`, Correia, Guimarães & Zylkin 2020)—straight from Python stdlib to `16,637 bytes` (`16.25 KiB`) of raw 32-bit ARM64 + 128-bit NEON machine code.**

Zero `clang`, zero `as`, zero `ld`, zero `codesign`, and zero `libc`/`libm` function calls (`nm -u`, `otool -Iv`, and indirect `blr` calls are all strictly empty; the Mach-O header carries only the `/usr/lib/libSystem.B.dylib` `LC_LOAD_DYLIB` entry required by macOS `dyld`). Every OS syscall traps directly to XNU via `svc #0x80`, every transcendental (`exp`, `ln`, Lanczos `lgamma`) is emitted inline in raw FP64 AArch64 instructions, and the binary carries its own inline SHA-256 `LC_CODE_SIGNATURE` (`codesign -vvv` valid on disk).

- **Live StataNow SE `ppmlhdfe 2.3.3` Parity (Class B: `betas < 3e-13`, `SEs < 4e-9` relative error):** Verified at 17 significant digits (`%.16e`) across **four datasets**, including **USITC ITPD-E Release 2025** (`225,691 -> 197,873` rows, `49,932` 3-way structural gravity FEs, `70,755` exact zeros, `27,818` exact separated + singleton drops), **IMF PortWatch** (`80,332` daily chokepoint flows, `2,606` zeros), **USITC `gegravity` 2006**, and an adversarial 3-way separation fixture.
- **`9.0×–56.8×` faster end-to-end (`8.9×–125.5×` compute-only) than live StataNow SE `ppmlhdfe 2.3.3` on the exact same Apple M4** (`3.9×–21.8×` less peak RAM), and **`2.4×–130.4×` faster end-to-end wall-clock (`1.99×` compute-only on 3-way ITPD-E, `2.13×` on PortWatch) than Python `pyfixest 0.70.1` (`MapDemeaner(backend="rust")`) on Apple M5**, using **`8.8×–110.1×` less peak RAM**.
- **Honest matched C baselines included:** Against a matched single-core `clang -O3 -mcpu=native` implementation of the exact same algorithm (with identical post-allocation compute timer boundaries), `silicon_ppmlhdfe` matches or slightly beats C on 2-way PortWatch (`159.7 ms` vs `160.5 ms` on M4; `231.2 ms` vs `264.3 ms` on M5), is **`35%` slower** than single-core C on cache-scattered 3-way ITPD-E on M4 (`962.7 ms` vs `712.7 ms`; `10%` slower on M5 at `873.3 ms` vs `794.3 ms`), and loses to our multi-core pthreads C baseline by **`2.3×–3.3×`** on large panels because the raw binary is intentionally single-threaded.

```stata
* Exact StataNow SE command (USITC ITPD-E R2025 · 8,616.5 ms batch / 8,510.0 ms compute on M4):
ppmlhdfe y x0 x1 x2 x3, absorb(fe1 fe2 fe3) vce(cluster cl)
```

```bash
# Exact 16.25 KiB raw ARM64 silicon equivalent (962.7 ms end-to-end on the same M4):
./build/silicon_ppmlhdfe data/itpde_2025_gravity_3way.bin
```

---

## Contents

1. [Headline Benchmarks: Apple M4 vs. StataNow SE & Apple M5 5-Way](#1-headline-benchmarks-apple-m4-vs-statanow-se--apple-m5-5-way)
2. [How the 2,472-Instruction PPML-HDFE Kernel Works](#2-how-the-2472-instruction-ppml-hdfe-kernel-works)
3. [17-Digit Verification Against Live StataNow SE `ppmlhdfe 2.3.3`](#3-17-digit-verification-against-live-statanow-se-ppmlhdfe-233)
4. [Real Trade Economics: USITC ITPD-E Release 2025 & IMF PortWatch](#4-real-trade-economics-usitc-itpd-e-release-2025--imf-portwatch)
5. [Inside the `16,637-Byte` Binary: Raw Hex, Mach-O & Live Disassembly](#5-inside-the-16637-byte-binary-raw-hex-mach-o--live-disassembly)
6. [Scope, Limitations & Where We Lose](#6-scope-limitations--where-we-lose)
7. [Reproduce Everything](#7-reproduce-everything)
8. [Repository Map & References](#8-repository-map--references)

---

## 1. Headline Benchmarks: Apple M4 vs. StataNow SE & Apple M5 5-Way

![Apple M4 vs StataNow SE and Apple M5 5-Way Benchmarks](assets/benchmark_ppmlhdfe.png)

### Panel A: Head-to-Head on Apple M4 (`benchmarks/results_stata_mm4.json`)

Measured on the **exact same Apple M4 Mac Mini (`arm64`)** against **StataNow SE** running **`ppmlhdfe 2.3.3` (02nov2025)**, **`reghdfe 6.13.1`**, and **`ftools 2.50.0`**. Stata timings use Stata's default `tol(1e-8)` (fastest fair Stata baseline), while `silicon_ppmlhdfe` and both C baselines run at tightened `tol = 1e-11` / `inner_tol = 1e-12`. Speedups compare **compute-to-compute** (`Stata compute / silicon compute`) and **end-to-end wall-clock** (`Stata batch / silicon wall`) separately.

| Dataset (Apple M4) | Raw ARM64 `silicon_ppmlhdfe` (`16.25 KiB`) | Matched C `-O3` (1-core) | Multi-Core C `-O3` (pthreads) | StataNow SE `ppmlhdfe 2.3.3` (compute / batch) | Speedup vs. Stata (compute / wall) |
|---|---:|---:|---:|---:|---:|
| **USITC `gegravity` 2006** (2-way)<br>`N = 900`, `30 + 30` FEs, `465` clusters | **5.60 ms** wall<br>*(2.33 ms comp · 1.53 MiB)* | 5.55 ms wall<br>*(2.15 ms comp)* | 5.00 ms wall<br>*(1.21 ms comp)* | 188.5 ms / 225.4 ms<br>*(32.47 MiB)* | **81.0× / 40.3×** |
| **3-Way Separation Edge Fixture**<br>`N = 1,203 -> 1,156` (47 dropped), 3-way | **5.08 ms** wall<br>*(1.99 ms comp · 1.55 MiB)* | 5.00 ms wall<br>*(1.97 ms comp)* | 4.15 ms wall<br>*(1.09 ms comp)* | 250.0 ms / 288.8 ms<br>*(33.81 MiB)* | **125.5× / 56.8×** |
| **IMF PortWatch 80k** (2-way)<br>`N = 80,332`, `28 + 2,869` FEs, `2,606` zeros | **159.72 ms** wall<br>*(154.94 ms comp · 18.75 MiB)* | 160.51 ms wall<br>*(156.05 ms comp)* | 63.36 ms wall<br>*(58.46 ms comp)* | 1,474.5 ms / 1,549.9 ms<br>*(103.86 MiB)* | **9.5× / 9.7×** |
| **USITC ITPD-E R2025** (3-way)<br>`N = 225,691 -> 197,873`, `49,932` FEs, `27,818` dropped | **962.66 ms** wall<br>*(957.91 ms comp · 45.47 MiB)* | 712.66 ms wall<br>*(707.89 ms comp)* | 311.27 ms wall<br>*(306.85 ms comp)* | 8,510.0 ms / 8,616.5 ms<br>*(177.43 MiB)* | **8.9× / 9.0×** |

### Panel B: 5-Way Comparison on Apple M5 (`benchmarks/results_apple_m5.json`)

Measured end-to-end and compute-only on Apple M5 (`24 GB`, macOS 27.3.1) with aligned post-allocation compute timers across `silicon_ppmlhdfe`, matched single-core C, multi-core C, Python **`pyfixest 0.70.1`** (`MapDemeaner(backend="rust")`, `iwls_tol=1e-11`), and **`statsmodels`** (explicit FE dummies on small panels).

| Dataset (Apple M5) | Raw ARM64 (`16.25 KiB`) | Matched C `-O3 -mcpu=native` (`49.8 KiB`) | Multi-Core C (`49.9 KiB`) | Python `pyfixest` (Rust MAP) | Python `statsmodels` (dense FE) |
|---|---:|---:|---:|---:|---:|
| **USITC `gegravity` 2006** | **5.37 ms** wall *(2.21 ms comp · 1.59 MiB)* | 5.09 ms *(2.08 ms)* | 4.30 ms *(1.17 ms)* | 624.2 ms *(406.2 ms · 175.1 MiB)* | 690.2 ms *(12.2 ms · 178.2 MiB)* |
| **3-Way Separation Fixture** | **5.21 ms** wall *(1.95 ms comp · 1.61 MiB)* | 5.26 ms *(1.94 ms)* | 4.29 ms *(1.05 ms)* | 679.8 ms *(425.3 ms · 175.4 MiB)* | 1,819.4 ms *(1,198.5 ms · 575.1 MiB)* |
| **IMF PortWatch 80k** | **231.24 ms** wall *(224.48 ms comp · 18.81 MiB)* | 264.30 ms *(256.32 ms)* | 70.61 ms *(64.27 ms)* | 694.0 ms *(478.3 ms · 238.9 MiB)* | Skipped *(2,897 dense FEs)* |
| **USITC ITPD-E R2025 3-Way** | **873.33 ms** wall *(868.44 ms comp · 45.53 MiB)* | 794.34 ms *(788.15 ms)* | 376.80 ms *(369.03 ms)* | 2,056.7 ms *(1,730.0 ms · 401.9 MiB)* | Skipped *(49,932 dense FEs)* |

> **Wall vs. compute note on `pyfixest 0.70.1`:** End-to-end wall-clock ratios (`2.4×–130.4×`) include Python interpreter startup (`~200–325 ms`) on small panels; on compute-only time, `silicon_ppmlhdfe` is **`1.99×`** faster on USITC ITPD-E (`868.4 ms` vs `1,730.0 ms`), **`2.13×`** faster on IMF PortWatch (`224.5 ms` vs `478.3 ms`), and **`183×–218×`** faster on the small panels. On ITPD-E R2025, `pyfixest`'s default `LsmrDemeaner(backend='within')` fails to converge at `iwls_tol=1e-11` (`ValueError`), requiring `MapDemeaner(backend="rust")`, which drops `27,814` rows (`N_USED = 197,877`, missing 4 cascading singletons after separation), whereas `silicon_ppmlhdfe` reproduces Stata `ppmlhdfe 2.3.3`'s exact `N_USED = 197,873` (`27,195` separated + `623` singletons).

---

## 2. How the 2,472-Instruction PPML-HDFE Kernel Works

```mermaid
flowchart LR
    A["PPMLHF01 Binary<br/>(y, X, fe1, fe2, [fe3], cl)"] -->|"XNU svc #0x80<br/>open + fstat64 + mmap<br/>+ bounds/NaN check"| B["Stage 1: Iterative<br/>sep(fe) Zero-Cell +<br/>Singleton Cascade"]
    B --> C["Stage 2: IRLS Outer Loop<br/>w = mu = exp(eta)<br/>z = eta - 1 + y/mu"]
    C --> D["Warm-Started Z +<br/>Loose-to-Tight Tol<br/>(1e-4 -> 1e-12)"]
    D --> E["Weighted Symmetric CG<br/>T = P1 P2 [P3 P2] P1<br/>Fused NEON AXPY+WDOT"]
    E --> F["4-Wide NEON X'WX +<br/>Scaled Gauss-Jordan +<br/>Inline Cody-Waite exp"]
    F -->|"eps >= 1e-11"| C
    F -->|"converged"| G["Stage 3: Final X Polish<br/>vce_asymptotic HC1/CRV1<br/>Lanczos LL + 17-Digit I/O"]
```

Every algorithmic stage runs in raw AArch64 + NEON instructions emitted by `silicon/kernel_ppmlhdfe.py`:

1. **Direct XNU Memory, `fstat64` Bounds Checking & Zero-`mov x*, sp` Layout:** Opens the `PPMLHF01` file (`SYS_open=5`), checks exact on-disk file length via `SYS_fstat64=339` against overflow-checked header dimensions (`N, G1, G2, G3, G_cl <= 2^28`, `1 <= K <= 16`), maps the dataset read-only (`SYS_mmap=197`), allocates one page-aligned anonymous RW slab (`MAP_PRIVATE | MAP_ANON`) whose first 640 bytes hold `STATE` in `X28`, and validates every row (`y[i]` finite and `>= 0`, `X` finite, `fe_m[i] < G_m`, `cl[i] < G_cl`) before starting the compute timer.
2. **Exact Iterative `sep(fe)` Separation & Singleton Cascade:** Loops over active observations accumulating group counts `cnt_m[g]` and outcome sums `sumy_m[g]` across all 2 or 3 FE dimensions (`fe1`, `fe2`, optional `fe3`). Drops any row in an all-zero FE cell (`sumy_m[g] == 0.0`, exact `sep(fe)`) or singleton (`cnt_m[g] <= 1`) until a full pass drops zero rows. Rejects `N_eff <= 1` (exit `6`) or `G_cl_act <= 1` (exit `8`) cleanly without dividing by zero.
3. **Zero-`libm` FP64 Transcendentals (Directly Tested Against 60-Digit `Decimal`):**
   - **`_exp_f64`:** Cody-Waite range reduction (`ln2_hi` + `ln2_lo`) + **degree-13 Taylor** Horner polynomial + IEEE-754 exponent scaling `((k + 1023) << 52)` (**`<= 1.5 ULP`**, measured `1.02 ULP` max across `[-500, 500]`).
   - **`_ln_f64`:** IEEE-754 bit extraction into $m \in [\sqrt{1/2}, \sqrt{2})$ + **degree-19 odd Taylor** series in $s = (m-1)/(m+1)$ (**`<= 3 ULP`**, measured `2.55 ULP` max across `[1e-12, 1e12]`).
   - **`_lgamma_f64`:** Paul Godfrey's Lanczos $(g=7, n=9)$ approximation calling `_ln_f64` for continuous/integer Poisson log-likelihood (`< 2e-15` relative error).
4. **Weighted Symmetric Conjugate Gradient (`accelerate(cg)`) + Warm-Starting + Loose-to-Tight Tolerance:**
   - Precomputes inverse FE weight sums $\text{inv\_w}_m[g] = (\sum_{i \in g} \mu_i)^{-1}$ once per IRLS iteration.
   - Exploits $P_{W^{(t)}}^{\perp} \tilde{X}^{(t-1)} = P_{W^{(t)}}^{\perp} X$ to warm-start $Z^{(t)} = [Z_0^{(t-1)} + (z^{(t)} - z^{(t-1)}), \tilde{X}^{(t-1)}]$ across IRLS steps, tightening `inner_tol` dynamically from `1e-4` to `1e-12`.
   - Applies the $W$-self-adjoint symmetric projection operator $T = P_1 P_2 P_1$ (2-way) or $T = P_1 P_2 P_3 P_2 P_1$ (3-way) inside Weighted CG: `_weighted_sweep` uses 256-bit NEON `stp_q` zeroing + 4× unrolled scalar pointer-stepping scatter/gather, while the CG vector updates (`_cg_sub_wdot_neon`, `_cg_axpy_wdot_neon`, `_cg_p_update_neon`) and weighted Gram dot products (`_wdot_neon`) run in 128-bit NEON FP64 (`fmla.2d`, `fmls.2d`, `fmul.2d`, `faddp.2d`).
5. **Scaled Singularity Guard, Exact `vce_asymptotic` Variance & Explicit Failure Status:**
   - Both IRLS and final Stage-3 bread inversions $B = (\tilde{X}' W \tilde{X})^{-1}$ enforce a scale-aware pivot threshold $\max(10^{-30}, 10^{-12} \cdot \max_{r,c}|A_{rc}|)$ and reject non-finite entries (exit `7`).
   - Computes Stata `ppmlhdfe`'s default `vce_asymptotic` variance scaling ($q_{\text{HC1}} = \frac{N}{N-1}$, $q_{\text{CRV1}} = \frac{G_{\text{cl}}}{G_{\text{cl}}-1}$, matching `ppmlhdfe.mata`/`reghdfe.mata` rather than finite-sample rank-adjusted degrees of freedom), rejects non-finite variances before zero-flooring (exit `9`), emits `CONVERGED`, `CG_FAILED`, and `ETA_CLAMPED` diagnostic flags, exits `9` on IRLS/CG non-convergence or non-finite outputs, exits `10` if $\eta$ hits the `[-500, 500]` clamp (signaling possible regressor-driven separation), and formats 17-significant-digit `%.16e` stdout (within `<= 3 ULP`, with explicit `nan`/`inf`/`-inf` guards).

---

## 3. 17-Digit Verification Against Live StataNow SE `ppmlhdfe 2.3.3`

**Parity Class: Class B (iterative unique convex optimum).** Both `ppmlhdfe 2.3.3` (`tol(1e-11)`) and `silicon_ppmlhdfe` (`OUTER_TOL = 1e-11`, `TARGET_INNER_TOL = 1e-12`) are tightened so every coefficient, CRV1/HC1 SE, log-likelihood, and deviance agrees within **`betas < 3e-13`** and **`SEs < 4e-9`** relative error across all four datasets (`tests/test_parity.py` enforces `< 1e-8` vs Stata and `< 1e-10` vs matched C).

### Panel A: USITC ITPD-E Release 2025 — 3-Way Structural Gravity (`N = 225,691 -> 197,873`, `27,818` dropped)

| Quantity | Live StataNow SE `ppmlhdfe 2.3.3` | Raw ARM64 `silicon_ppmlhdfe` (`16.25 KiB`) | Rel. Error |
|---|---:|---:|---:|
| `N_USED` / `N_DROPPED` / `N_CLUST` | `197,873` / `27,818` / `40,797` | `197,873` / `27,818` / `40,797` | Exact |
| `BETA_0` (`intl_2007`) | `1.9908647522811998e-01` | `1.9908647522812836e-01` | `4.2e-14` |
| `BETA_1` (`intl_2011`) | `3.1480734398881116e-01` | `3.1480734398881177e-01` | `1.9e-15` |
| `BETA_2` (`intl_2015`) | `3.3941321837592858e-01` | `3.3941321837593377e-01` | `1.5e-14` |
| `BETA_3` (`intl_2019`) | `8.2036183799797158e-01` | `8.2036183799796337e-01` | `1.0e-14` |
| `SE_CRV1_0` (`intl_2007`) | `2.0794751624844184e-02` | `2.0794751624730944e-02` | `5.4e-12` |
| `SE_CRV1_1` (`intl_2011`) | `4.8010189456583849e-02` | `4.8010189456384520e-02` | `4.2e-12` |
| `SE_CRV1_2` (`intl_2015`) | `4.9081258087472726e-02` | `4.9081258087070300e-02` | `8.2e-12` |
| `SE_CRV1_3` (`intl_2019`) | `7.1276384580492569e-02` | `7.1276384579776704e-02` | `1.0e-11` |
| `SE_HC1_0..3` (max rel err) | exact match | exact to 10+ digits | `1.1e-11` |
| `LOG_LIK` | `-3.6723419864407000e+06` | `-3.6723419863848400e+06` | `1.5e-11` |
| `DEVIANCE` | `6.8675996587020513e+06` | `6.8675996587228544e+06` | `3.0e-12` |

### Panel B: Exact Max Relative Error Across All Four Datasets (Computed From `benchmarks/results_stata_mm4.json` vs. Stata `tol(1e-11)`)

| Dataset | FE Structure | `N_USED` (Dropped) | Max `BETA` Rel. Err | Max `SE_CRV1` Rel. Err | Max `SE_HC1` Rel. Err | `LOG_LIK` Rel. Err |
|---|---|---:|---:|---:|---:|---:|
| **USITC `gegravity` 2006** | 2-way (`30 + 30`) | `900` (`0`) | `2.01e-14` *(2.03e-13 live)* | **`2.76e-09`** | **`3.90e-09`** | `4.57e-13` |
| **3-Way Separation Edge** | 3-way (`82 + 82 + 242`) | `1,156` (`44 sep + 3 sing`) | `1.63e-15` | `5.40e-10` | `3.49e-10` | `6.21e-15` |
| **IMF PortWatch 80k** | 2-way (`28 + 2,869`) | `80,332` (`0`, `2,606` zeros) | `9.87e-14` | `2.43e-11` | `3.84e-12` | `2.43e-14` |
| **USITC ITPD-E R2025** | 3-way (`1,171 + 1,172 + 47,589`) | `197,873` (`27,195 sep + 623 sing`) | `4.07e-14` | `1.00e-11` | `1.07e-11` | `1.53e-11` |

*Note: `silicon_ppmlhdfe` and both C baselines agree with each other on SEs to `< 1e-13` across all four datasets; the `2.76e-9` / `3.90e-9` gap on `gegravity` reflects stopping-tolerance differences between our CG implementation and Stata `ppmlhdfe`.*

---

## 4. Real Trade Economics: USITC ITPD-E Release 2025 & IMF PortWatch

1. **Declining International Border Frictions (USITC ITPD-E Release 2025, Goods 2003–2019):**
   Estimating the Bergstrand-Larch-Yotov (2015) structural gravity specification with exporter-year (`1,171`), importer-year (`1,172`), and bilateral pair (`47,589`) FEs across `225,691` international + domestic goods flows (`70,755` exact zeros; `27,818` separated/singleton observations pruned automatically):
   - Across the selected benchmark years (2007, 2011, 2015, 2019 relative to 2003), the point estimates on international trade relative to domestic sales increase monotonically: **`+0.199`** in 2007 (`SE = 0.021`), **`+0.315`** in 2011 (`SE = 0.048`), **`+0.339`** in 2015 (`SE = 0.049`), and **`+0.820`** in 2019 (`SE = 0.071`)—a `127%` cumulative expansion ($\exp(0.820) - 1$) in cross-border relative to internal trade after sweeping out multilateral resistance and time-invariant bilateral geography.
2. **Global Maritime Chokepoint Throughput Association (IMF PortWatch 2019–2026):**
   Absorbing `28` chokepoint FEs + `2,869` daily calendar-date FEs on `80,332` daily chokepoint deadweight-tonnage records (`2,606` exact zero-tonnage days) with `2,660` port×year-month clusters and regressors $\ln(1 + n_{\text{type}})$ (log of `1 + daily ship count` by vessel class) yields positive Poisson elasticities **with respect to `1 + ship count`** (corresponding to vessel-count elasticities $\beta \cdot \frac{n}{1+n}$ for positive counts $n$) for dry bulk (`+0.517`, `SE = 0.0077`), tankers (`+0.257`, `SE = 0.0076`), and containers (`+0.164`, `SE = 0.0054`), with CRV1 clustering inflating SEs `1.2×–2.1×` over HC1. Because aggregate vessel deadweight capacity is mechanically related to vessel counts, this specification is a descriptive accounting relationship used as an 80k-row real-world 2-way PPML benchmark with exact zeros rather than a causal estimate.

---

## 5. Inside the `16,637-Byte` Binary: Raw Hex, Mach-O & Live Disassembly

`silicon/macho.py` emits one 16 KiB Apple Silicon VM page (`0x0000..0x3FFF`) holding the Mach-O header, 10 load commands (including the macOS-required `/usr/lib/libSystem.B.dylib` `LC_LOAD_DYLIB` entry for `dyld`), `2,472` raw 32-bit AArch64+NEON instruction words (`9,888 B` in `__TEXT,__text`), and `809 B` of IEEE-754 constants (`__TEXT,__const`), followed by a `253 B` inline SHA-256 `CS_CodeDirectory` in `__LINKEDIT`.

- `nm -u build/silicon_ppmlhdfe`: **exit 0, strictly empty (0 undefined external symbols)**
- `otool -Iv build/silicon_ppmlhdfe`: **strictly empty (0 indirect symbol stubs)** and **0 `blr` indirect calls**
- `codesign -vvv build/silicon_ppmlhdfe`: **`valid on disk`, `satisfies its Designated Requirement`**
- `otool -tv build/silicon_ppmlhdfe | grep -E 'mov\s+x[0-9]+,\s*sp'`: **0 matches**

### Actual Raw 32-Bit Machine Words (`otool -tvj build/silicon_ppmlhdfe`)

```text
  Virtual Addr      Raw 32-bit Hex   Disassembly                       Meaning
  ───────────────────────────────────────────────────────────────────────────────────────────────────
  0000000100001000  f100081f         cmp     x0, #0x2                  ; require argc >= 2
  0000000100001004  5400008a         b.ge    0x100001014               ; proceed if ok
  0000000100001014  f9400433         ldr     x19, [x1, #0x8]           ; x19 = argv[1]
  0000000100001024  d28000b0         mov     x16, #0x5                 ; XNU SYS_open
  0000000100001028  d4001001         svc     #0x80                     ; trap directly to XNU kernel
  ───────────────────────────────────────────────────────────────────────────────────────────────────
  0000000100002a5c  ad404430         ldp     q16, q17, [x1]            ; load 4x FP64 CG residual r
  0000000100002a60  acc14c72         ldp     q18, q19, [x3], #0x20     ; load 4x FP64 q = (I-T)p
  0000000100002a64  4ee7ce50         fmls.2d v16, v18, v7              ; r -= alpha * q (4-wide NEON)
  0000000100002a70  acc15494         ldp     q20, q21, [x4], #0x20     ; load 4x FP64 weights mu
  0000000100002a74  6e70de94         fmul.2d v20, v20, v16             ; w * r
  0000000100002a7c  4e70ce80         fmla.2d v0, v20, v16              ; rs_new += w * r^2 (dual acc)
  ───────────────────────────────────────────────────────────────────────────────────────────────────
  00000001000030dc  5c003221         ldr     d1, 0x100003720           ; 1 / ln(2)
  00000001000030e0  1e610801         fmul    d1, d0, d1                ; x / ln(2)
  00000001000030e4  9e600029         fcvtns  x9, d1                    ; k = round(x / ln(2))
  00000001000030f0  1f438043         fmsub   d3, d2, d3, d0            ; Cody-Waite r = x - k*ln2_hi
  00000001000030f8  1f448c43         fmsub   d3, d2, d4, d3            ; r -= k*ln2_lo (53-bit exact)
  00000001000030fc  1000326a         adr     x10, #1612                ; degree-13 Taylor exp(r) table
```

---

## 6. Scope, Limitations & Where We Lose

**Where `silicon_ppmlhdfe` loses (measured honestly):**
1. **Multi-Core C (`build/c_ppmlhdfe_mt`) wins by `2.3×–3.3×` on large panels:** Because `silicon_ppmlhdfe` links zero `libc`/`libpthread`, it runs single-threaded. Parallelizing the `K + 1` independent CG columns across POSIX threads cuts USITC ITPD-E R2025 from `962.7 ms` to `311.3 ms` on M4 (`3.09×` faster) and `873.3 ms` to `376.8 ms` on M5 (`2.32×` faster), and cuts IMF PortWatch from `159.7 ms` to `63.4 ms` on M4 (`2.52×`) and `231.2 ms` to `70.6 ms` on M5 (`3.27×`).
2. **Single-Core `clang -O3` wins on cache-scattered 3-way FEs:** ARM64 NEON has no hardware gather/scatter instruction, so random-access memory latency into the `47,589`-element pair accumulator dominates 3-way ITPD-E: `silicon_ppmlhdfe` is **`35%` slower** than single-core C `-O3` on Apple M4 (`962.66 ms` vs `712.66 ms`) and **`10%` slower** on Apple M5 (`873.33 ms` vs `794.34 ms`). On 2-way panels (PortWatch 80k, `gegravity`), raw ARM64 matches or slightly beats single-core `clang -O3` (`159.7 ms` vs `160.5 ms` on M4; `231.2 ms` vs `264.3 ms` on M5).
3. **Full 87.5M-row ITPD-E industry stack:** Dedicated C++/Rust multi-threaded engines such as USITC's FastHDFE or `fixest::fepois` remain the right choice for multi-gigabyte 87M-row panels or interactive multi-model workflows.

**Not supported in this `16.25 KiB` kernel (and explicit failure semantics):**
- **Regressor-driven separation (`sep(simplex)` / `sep(relu)`):** Stage 1 implements exact iterative `sep(fe)` all-zero FE cell screening + cascading singletons, but omits simplex / iterative rectification (ReLU) checks. If a covariate perfectly predicts `y == 0` while every FE cell still contains positive outcomes, the Poisson MLE does not exist ($\beta \to -\infty$, $\eta \to -\infty$); IRLS drives $\eta$ to the `[-500, 500]` clamp, emits `ETA_CLAMPED > 0`, and **exits non-zero (`10`)** rather than silently returning clamped estimates with exit `0` (verified by a Correia-Guimarães-Zylkin 2019 counterexample test in `tests/test_parity.py`).
- **Absorbed FE rank & connected components:** Neither `silicon_ppmlhdfe` nor the C baselines compute effective absorbed FE rank, disconnected bipartite/tripartite components, or FE-in-cluster nesting degrees of freedom. Both match Stata `ppmlhdfe`'s default `vce_asymptotic` scaling ($N/(N-1)$ for HC1, $G_{\text{cl}}/(G_{\text{cl}}-1)$ for CRV1), not finite-sample rank-adjusted degrees of freedom.
- **Full-rank design & cluster requirements:** Assumes full-rank `X` after FE projection (`1 <= K <= 16`) and at least 2 active clusters (`G_cl_act >= 2`); collinear/singular `XtWX` exits `7`, single-cluster exits `8`, non-convergence exits `9`, and malformed/out-of-bounds/non-finite/negative inputs exit `3` or `4`.
- **Feature scope & platform:** No `G > 3` FE dimensions, continuous-slope FEs (`fe#c.x`), multi-way (2+ way) clustering, weights/offsets, or non-Apple-Silicon binaries (`baselines/c/ppmlhdfe.c` is portable POSIX C).
- **Raw-data provenance:** `data/manifest.json` SHA-256 receipts verify the four shipped derived `PPMLHF01` binary datasets; upstream raw downloads (USITC ITPD-E portal, USITC `gegravity` sample, IMF PortWatch portal) are not redistributed in git. When rebuilding from local raw files via `scripts/build_data.py`, raw file sizes/SHA-256 hashes are recorded and stale `reference_stata_ppmlhdfe` entries are dropped automatically whenever a derived binary hash changes.

---

## 7. Reproduce Everything

```bash
# 1. Emit build/silicon_ppmlhdfe (16,637 bytes, Python stdlib only — zero compiler)
PYTHONPATH=. python3 silicon/kernel_ppmlhdfe.py

# 2. Run on all 4 primary-source & edge datasets
./build/silicon_ppmlhdfe data/gegravity_2006.bin
./build/silicon_ppmlhdfe data/edge_separation_3way.bin
./build/silicon_ppmlhdfe data/portwatch_ppml_80k.bin
./build/silicon_ppmlhdfe data/itpde_2025_gravity_3way.bin

# 3. Run the 6-gate local CI suite (emits silicon binary, compiles C -O3 + C-MT,
#    runs ruff, verifies codesign/nm/otool-Iv/zero-mov-sp/path+email-leaks/24 pytest checks & SHA-256)
bash scripts/verify.sh

# 4. Re-run 5-way Apple Silicon benchmarks and regenerate publication chart
uv run --with numpy,pandas,pyfixest,statsmodels python3 benchmarks/run_benchmarks.py
uv run --with numpy,matplotlib python3 benchmarks/plot_results.py
```

---

## 8. Repository Map & References

```text
ppmlhdfe-silicon/
├── silicon/
│   ├── arm64.py                      # Two-pass 32-bit AArch64 + NEON + CNTVCT_EL0 encoder
│   ├── macho.py                      # Raw Mach-O 64-bit + inline SHA-256 LC_CODE_SIGNATURE
│   ├── runtime_helpers.py            # Direct XNU svc #0x80 syscalls (incl. SYS_fstat64)
│   └── kernel_ppmlhdfe.py            # Complete 2-way & 3-way PPML-HDFE emitter (2,472 instrs)
├── data/
│   ├── gegravity_2006.bin            # USITC / Yotov et al. (2016) 2-way gravity (900 rows)
│   ├── edge_separation_3way.bin      # 3-way sep(fe) + cascading singleton fixture (1,203 rows)
│   ├── portwatch_ppml_80k.bin        # IMF PortWatch daily chokepoints (80,332 rows, 2,606 zeros)
│   ├── itpde_2025_gravity_3way.bin   # USITC ITPD-E R2025 3-way gravity (225,691 rows, 49,932 FEs)
│   └── manifest.json                 # SHA-256 receipts & live StataNow SE ppmlhdfe 2.3.3 oracles
├── baselines/
│   ├── c/ppmlhdfe.c                  # Matched single-core clang -O3 -mcpu=native baseline
│   ├── c/ppmlhdfe_mt.c               # Multi-core pthreads clang -O3 -mcpu=native baseline
│   └── python/bench_{pyfixest,statsmodels}.py
├── benchmarks/
│   ├── run_benchmarks.py             # 5-way Apple Silicon /usr/bin/time -l benchmark harness
│   ├── plot_results.py               # Publication chart generator
│   ├── results_apple_m5.json         # Live Apple M5 5-way results
│   └── results_stata_mm4.json        # Live Apple M4 head-to-head vs StataNow SE ppmlhdfe 2.3.3
├── tests/
│   ├── test_parity.py                # 17-digit Class B parity, exp/ln ULP, & adversarial safety tests
│   └── test_binary_hygiene.py        # <=64 KiB, codesign, nm -u, otool -Iv, zero mov x*,sp, leak & SHA-256
├── assets/
│   ├── header.jpg                    # Header plate
│   └── benchmark_ppmlhdfe.png        # Verified 2-panel M4 vs Stata + M5 5-way chart
└── scripts/
    ├── build_data.py                 # Dataset & PPMLHF01 binary builder (hash-checked ref preservation)
    └── verify.sh                     # 6-gate executable local CI
```

### Academic & Primary Data References
- **Correia, S., Guimarães, P., & Zylkin, T. (2020).** *Fast Poisson estimation with high-dimensional fixed effects.* The Stata Journal, 20(1), 95–115 (`ppmlhdfe`).
- **Correia, S., Guimarães, P., & Zylkin, T. (2019).** *Verifying the existence of maximum likelihood estimates for generalized linear models.* arXiv:1903.01633.
- **Santos Silva, J. M. C., & Tenreyro, S. (2006).** *The Log of Gravity.* Review of Economics and Statistics, 88(4), 641–658.
- **Bergstrand, J. H., Larch, M., & Yotov, Y. V. (2015).** *Economic integration agreements, border effects, and distance elasticities in the gravity equation.* European Economic Review, 78, 307–327.
- **Borchert, I., Larch, M., Shikher, S., & Yotov, Y. V. (2021 / Release 2025).** *The International Trade and Production Database for Estimation (ITPD-E).* USITC Gravity Portal: https://www.usitc.gov/data/gravity/gravity_portal_itpd_e
- **Herman, P. (2021) / Yotov, Y. V., Piermartini, R., Monteiro, J.-A., & Larch, M. (2016).** *USITC `gegravity` Structural Gravity Sample (2006).* USITC Working Paper: https://www.usitc.gov/publications/332/working_papers/herman_2021_gegravity_modeling_in_python.pdf
- **IMF PortWatch.** *Daily Maritime Chokepoint Transit Statistics (2019–2026).* IMF / Oxford Environmental Change Institute: https://portwatch.imf.org/

---

*Built and verified on Apple M4 & Apple M5 (`arm64`) by Md Deluair Hossen. MIT License.*

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (ppmlhdfe-silicon):** **No — Rust / C (LLVM) (`-O3 -mcpu=native`) is strictly better here (`0.91×` vs matched 1-core auto-vectorized C / LLVM).** Beats matched 1-core C 1.14× on PortWatch 80k but trails 0.91× on ITPD-E (and multi-core C wins 2.35×); beats Rust-backed pyfixest 2–3× on wall time mainly via zero Python/Arrow overhead. Because Rust (`rustc -C opt-level=3 -C target-cpu=native` + `std::arch::aarch64`) shares the same LLVM AArch64 backend as Clang `-O3 -mcpu=native`, Rust/C delivers faster execution, compile-time safety, `x86_64`/Linux portability, and easy multi-core scaling without raw assembly maintenance.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched 1-Core C / LLVM (`-O3 -mcpu=native`, auto-vec) | Multi-Core C (`-O3 -mcpu=native`, pthreads) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`USITC ITPD-E R2025 3-Way HDFE (PortWatch 80k: 1.14×)`) | **`868.4 ms`** (`1.00×`) | `788.1 ms` (**`0.91×`**) | `369.0 ms` (`2.35×` faster) | `1,730.0 ms` (`pyfixest` Rust; `1.99×` compute / `2.4×` wall) |
| **Binary Footprint & Imports** | **`16,637 B`**, `143` NEON/Q ops, **`0` libc/libm imports** | `50,952 B` (`49.8 KiB`, `clang`/LLVM; same backend as `rustc`) | `51,056 B` (`49.9 KiB`, `pthread` + `libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked; multi-core | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

### Lower-Tail Two-Sided Audit Receipt (Apple M5 Max, Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **Primary Workload** | `data/itpde_2025_gravity_3way.bin` (3-way HDFE, `197,873` used rows, `49,932` FEs, 23 IRLS iters, 563 CG sweeps; 9 interleaved trials, `CNTVCT_EL0` compute median) |
| **`arm64_ms`** | **`782.637 ms`** (`787.317 ms` wall; improved `+3.2%` from pre-fix M5 Max baseline via pure assembly fixes, keeping `16,637 B` / `16.25 KiB`) |
| **`fair_c_ms`** | **`594.392 ms`** (`598.710 ms` wall; Apple Clang 21 `-O3 -mcpu=native -lm`, strict IEEE-754) |
| **`live_ratio`** | **`0.7595×`** (`fair_c_ms / arm64_ms`; paired median `0.7588×`; wall `0.7604×`) |
| **`prior_ratio`** | `0.91×` (`788.1 ms / 868.4 ms` on Apple M5) |
| **`asm_handicap_found`** | **Yes (partial, fixed cleanly):** replaced all 6 `eor.16b` zero idioms with `movi.2d #0`, vectorized `_ws_sub4` with paired `ldp w` + `ld1.d {v}[1]` + NEON `fsub.2d` + `ldp/stp q`, replaced branched `_ws_mean` with 4× branchless `fcsel`, upgraded `_cg_axpy_wdot_neon` from 2-wide single-acc to 4-wide dual-acc NEON, vectorized top-tested scalar `_cg_init_loop` and `_irls_zdiff` to 4-wide bottom-tested NEON, and paired `ldp w`/`ldp d` in `_ws_acc4` (`+1.9%` to `+8.8%` across all 4 datasets). |
| **`c_ffast_math_check`** | **CLEAN** (`clang -O3 -mcpu=native -lm`; zero `-ffast-math`, strict IEEE-754 FP64, identical `23` IRLS iters & `563` sweeps). |
| **`verdict`** | **`LLVM_WINS` (confirmed on 5-year ITPD-E at `0.76×`; ARM64 wins all other panels: PortWatch 80k `123.18 ms` vs `131.88 ms` = `1.071×`, `gegravity` `1.805 ms` vs `1.988 ms` = `1.102×`, `edge_separation_3way` `1.623 ms` vs `1.735 ms` = `1.069×`).** |

**Microarchitectural root cause (verified by hardware counters + falsifiable control):** On `itpde_2025_gravity_3way.bin`, raw ARM64 already beats Clang on weighted Gram products (`14.5 ms` vs `33.5 ms`) and CG vector ops (`85.2 ms` vs `102.0 ms`), and ties on `exp`/`ln`. The remaining gap lies almost entirely in `fe3` scatter-accumulate (`gsum[fe[i]] += w[i] * v[i]`): Apple Clang's loop unroller heuristically chooses **`U = 5`**, which accidentally phase-locks with ITPD-E's 5-year bilateral pair runs (`90.0%` of `fe3` runs have length 5; `92.7%` of `fe1` repeats at lag 5) inside Apple Silicon's per-PC Memory Dependence Predictor, allowing Slot 0 to predict no-alias across consecutive groups (`fe3 = 138.7 ms`), whereas ARM64's general power-of-two **`U = 4`** (`gcd(4, 5) = 1`) triggers MDP store-forwarding stalls/replays (`fe3 = 336.0 ms`). A controlled `runlen = 1..8` sweep confirms Clang itself hits an `8.9×–9.3×` cliff for every `runlen != 5`, and dropping year 5 of ITPD-E (4-year panel, `N = 183,021`) reverses the outcome completely: ARM64 (`U = 4`) runs `2,892.0 ms` vs. Clang (`U = 5`) `4,039.2 ms` (`1.397×`). Rather than overfitting ARM64 to `U = 5` or diverging algorithmically from C, we keep data-agnostic `U = 4` and report the honest `0.76×` live M5 Max result on 5-year ITPD-E.
