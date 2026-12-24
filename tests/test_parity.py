"""Parity Class B & numerical-safety verification: Raw ARM64 vs StataNow SE ppmlhdfe 2.3.3 vs C."""

from __future__ import annotations

import json
import math
import pathlib
import re
import struct
import subprocess
from decimal import Decimal, getcontext

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_ppmlhdfe"
C_BIN = REPO_ROOT / "build" / "c_ppmlhdfe"
C_MT_BIN = REPO_ROOT / "build" / "c_ppmlhdfe_mt"
ALL_BINS = [SILICON_BIN, C_BIN, C_MT_BIN]
MANIFEST = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

SCI_17_RE = re.compile(r"^-?\d\.\d{16}e[+-]\d{2,3}$")
REL_TOL = 1e-8  # Parity Class B threshold with tightened IRLS/HDFE tolerances
MAGIC = b"PPMLHF01"

# Exact expected separated vs singleton drop breakdowns verified against StataNow SE ppmlhdfe 2.3.3
EXPECTED_DROPS: dict[str, tuple[int, int, int]] = {
    "gegravity_2006": (0, 0, 0),
    "portwatch_ppml_80k": (0, 0, 0),
    "itpde_2025_gravity_3way": (27818, 27195, 623),
    "edge_separation_3way": (47, 44, 3),
}


def _run_and_parse(exe: pathlib.Path, bin_path: pathlib.Path) -> tuple[dict[str, float], dict[str, str]]:
    proc = subprocess.run([str(exe), str(bin_path)], capture_output=True, text=True, check=True)
    nums: dict[str, float] = {}
    raw: dict[str, str] = {}
    for line in proc.stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip()
            raw[k] = v
            nums[k] = float(v)
    return nums, raw


def _rel_err(actual: float, expected: float) -> float:
    denom = max(abs(expected), 1e-12)
    return abs(actual - expected) / denom


def _write_raw_bin(
    path: pathlib.Path,
    y: list[float],
    X_cols: list[list[float]],
    fe1: list[int],
    fe2: list[int],
    cl: list[int],
    fe3: list[int] | None = None,
    G1: int | None = None,
    G2: int | None = None,
    G3: int | None = None,
    G_cl: int | None = None,
) -> pathlib.Path:
    N = len(y)
    K = len(X_cols)
    g1 = G1 if G1 is not None else (max(fe1) + 1)
    g2 = G2 if G2 is not None else (max(fe2) + 1)
    g3 = G3 if G3 is not None else ((max(fe3) + 1) if fe3 is not None else 0)
    gcl = G_cl if G_cl is not None else (max(cl) + 1)
    hdr = struct.pack("<8sQQQQQQQ", MAGIC, N, K, g1, g2, g3, gcl, 0)
    body = bytearray(hdr)
    body.extend(struct.pack(f"<{N}d", *y))
    for col in X_cols:
        body.extend(struct.pack(f"<{N}d", *col))
    body.extend(struct.pack(f"<{N}I", *fe1))
    body.extend(struct.pack(f"<{N}I", *fe2))
    if fe3 is not None:
        body.extend(struct.pack(f"<{N}I", *fe3))
    body.extend(struct.pack(f"<{N}I", *cl))
    path.write_bytes(bytes(body))
    return path


@pytest.mark.parametrize("entry", MANIFEST["files"], ids=lambda e: pathlib.Path(e["file"]).stem)
def test_silicon_matches_stata_ppmlhdfe_and_c_baseline(entry: dict) -> None:
    bin_path = REPO_ROOT / entry["file"]
    stem = bin_path.stem
    ref = entry["reference_stata_ppmlhdfe"]
    K = int(entry["K"])

    sil, sil_raw = _run_and_parse(SILICON_BIN, bin_path)
    c_res, _ = _run_and_parse(C_BIN, bin_path)
    cmt_res, _ = _run_and_parse(C_MT_BIN, bin_path)

    # 1) Verify 17-significant-digit scientific formatting and clean convergence flags on stdout
    for key in (
        ["LOG_LIK", "DEVIANCE", "COMPUTE_MS"]
        + [f"BETA_{k}" for k in range(K)]
        + [f"SE_CRV1_{k}" for k in range(K)]
        + [f"SE_HC1_{k}" for k in range(K)]
    ):
        assert SCI_17_RE.match(sil_raw[key]), f"{key}={sil_raw[key]!r} is not 17-digit scientific format"

    for res in (sil, c_res, cmt_res):
        assert int(res["CONVERGED"]) == 1
        assert int(res["CG_FAILED"]) == 0
        assert int(res["ETA_CLAMPED"]) == 0

    # 2) Exact sample size, individual separated & singleton drops, clusters, and iteration counts
    exp_drop, exp_sep, exp_sing = EXPECTED_DROPS[stem]
    for label, res in (("silicon", sil), ("c", c_res), ("c_mt", cmt_res)):
        assert int(res["N_USED"]) == int(ref["N_USED"]), f"{label} N_USED mismatch"
        assert int(res["G_CL_ACTIVE"]) == int(ref["N_CLUST"]), f"{label} G_CL_ACTIVE mismatch"
        assert int(res["N_DROPPED"]) == exp_drop, f"{label} N_DROPPED mismatch"
        assert int(res["N_DROPPED_SEP"]) == exp_sep, f"{label} N_DROPPED_SEP mismatch"
        assert int(res["N_DROPPED_SINGLETON"]) == exp_sing, f"{label} N_DROPPED_SINGLETON mismatch"

    assert int(sil["IRLS_ITERS"]) == int(c_res["IRLS_ITERS"]) == int(cmt_res["IRLS_ITERS"])
    assert int(sil["MAP_SWEEPS"]) == int(c_res["MAP_SWEEPS"]) == int(cmt_res["MAP_SWEEPS"])

    # 3) Parity Class B (< 1e-8 rel err vs Stata) + tight silicon vs C / C-MT parity on ALL outputs
    for k in range(K):
        b_ref = float(ref["betas"][k])
        se_crv_ref = float(ref["se_crv1"][k])
        se_hc1_ref = float(ref["se_hc1"][k])

        assert _rel_err(sil[f"BETA_{k}"], b_ref) < REL_TOL
        assert _rel_err(sil[f"SE_CRV1_{k}"], se_crv_ref) < REL_TOL
        assert _rel_err(sil[f"SE_HC1_{k}"], se_hc1_ref) < REL_TOL

        # Full cross-check: silicon vs 1-core C and multi-core C on beta, CRV1 SE, and HC1 SE
        assert _rel_err(sil[f"BETA_{k}"], c_res[f"BETA_{k}"]) < 1e-10
        assert _rel_err(sil[f"SE_CRV1_{k}"], c_res[f"SE_CRV1_{k}"]) < 1e-10
        assert _rel_err(sil[f"SE_HC1_{k}"], c_res[f"SE_HC1_{k}"]) < 1e-10

        assert _rel_err(c_res[f"BETA_{k}"], cmt_res[f"BETA_{k}"]) < 1e-12
        assert _rel_err(c_res[f"SE_CRV1_{k}"], cmt_res[f"SE_CRV1_{k}"]) < 1e-12
        assert _rel_err(c_res[f"SE_HC1_{k}"], cmt_res[f"SE_HC1_{k}"]) < 1e-12

    for label, res in (("silicon", sil), ("c", c_res), ("c_mt", cmt_res)):
        assert _rel_err(res["LOG_LIK"], float(ref["log_lik"])) < REL_TOL, f"{label} LOG_LIK mismatch"
        assert _rel_err(res["DEVIANCE"], float(ref["deviance"])) < REL_TOL, f"{label} DEVIANCE mismatch"

    assert _rel_err(sil["LOG_LIK"], c_res["LOG_LIK"]) < 1e-10
    assert _rel_err(sil["DEVIANCE"], c_res["DEVIANCE"]) < 1e-10
    assert _rel_err(c_res["LOG_LIK"], cmt_res["LOG_LIK"]) < 1e-12
    assert _rel_err(c_res["DEVIANCE"], cmt_res["DEVIANCE"]) < 1e-12
    assert math.isfinite(sil["COMPUTE_MS"]) and sil["COMPUTE_MS"] > 0.0


def test_inline_exp_and_ln_polynomial_ulp_bounds() -> None:
    """Directly verify emitted degree-13 Taylor exp (<=1.5 ULP) & degree-19 odd Taylor ln (<=3 ULP)."""
    getcontext().prec = 60

    ln2_hi = 0.693147180369123816490
    ln2_lo = 1.90821492927058770002e-10
    inv_ln2 = 1.44269504088896340736
    exp_poly = [1.0 / math.factorial(k) for k in range(13, -1, -1)]
    ln_poly = [1.0 / k for k in range(19, 0, -2)]

    def eval_exp(x: float) -> float:
        k = round(x * inv_ln2)
        r = (x - k * ln2_hi) - k * ln2_lo
        p = exp_poly[0]
        for c in exp_poly[1:]:
            p = p * r + c
        return math.ldexp(p, k)

    def eval_ln(x: float) -> float:
        m, k = math.frexp(x)
        if m < math.sqrt(0.5):
            m *= 2.0
            k -= 1
        s = (m - 1.0) / (m + 1.0)
        s2 = s * s
        p = ln_poly[0]
        for c in ln_poly[1:]:
            p = p * s2 + c
        return (p * (2.0 * s) + k * ln2_lo) + k * ln2_hi

    max_exp_ulp = 0.0
    for x in [i * 0.137 for i in range(-3600, 3601)] + [-0.34657359, 0.34657359, 0.0]:
        exact = Decimal(x).exp()
        u = float(abs(Decimal(eval_exp(x)) - exact) / Decimal(math.ulp(float(exact))))
        max_exp_ulp = max(max_exp_ulp, u)
    assert max_exp_ulp <= 1.5, f"exp ULP exceeded bound: {max_exp_ulp:.3f}"

    max_ln_ulp = 0.0
    test_ln_xs = [10.0 ** (-12 + 24 * i / 4000) for i in range(4001)] + [
        1.0 + i * 1e-3 for i in range(1, 500)
    ]
    for x in test_ln_xs:
        exact = Decimal(x).ln()
        if exact == 0:
            assert eval_ln(x) == 0.0
            continue
        u = float(abs(Decimal(eval_ln(x)) - exact) / Decimal(math.ulp(float(exact))))
        max_ln_ulp = max(max_ln_ulp, u)
    assert max_ln_ulp <= 3.0, f"ln ULP exceeded bound: {max_ln_ulp:.3f}"


@pytest.mark.parametrize("exe", ALL_BINS, ids=lambda p: p.name)
def test_malformed_and_truncated_inputs_exit_cleanly(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    # 1) Truncated payload (header claims N=100, file has only 64 + 16 bytes)
    trunc = tmp_path / "truncated.bin"
    trunc.write_bytes(struct.pack("<8sQQQQQQQ", MAGIC, 100, 2, 10, 10, 0, 10, 0) + b"\x00" * 16)
    p = subprocess.run([str(exe), str(trunc)], capture_output=True, text=True)
    assert p.returncode == 3, f"{exe.name} truncated expected rc=3, got {p.returncode}"

    # 2) Overflow / invalid header dimension (N > 2^28)
    over = tmp_path / "overflow.bin"
    over.write_bytes(struct.pack("<8sQQQQQQQ", MAGIC, 1 << 30, 2, 10, 10, 0, 10, 0))
    p = subprocess.run([str(exe), str(over)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} overflow expected rc=4, got {p.returncode}"

    # 3) Out-of-bounds FE index (fe1[0] == G1)
    oob_fe = _write_raw_bin(
        tmp_path / "oob_fe.bin",
        y=[1.0, 2.0, 3.0, 4.0],
        X_cols=[[0.1, 0.2, 0.3, 0.4]],
        fe1=[2, 0, 1, 1],
        fe2=[0, 1, 0, 1],
        cl=[0, 0, 1, 1],
        G1=2,
        G2=2,
        G_cl=2,
    )
    p = subprocess.run([str(exe), str(oob_fe)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} OOB FE expected rc=4, got {p.returncode}"

    # 4) Out-of-bounds cluster index (cl[3] == G_cl)
    oob_cl = _write_raw_bin(
        tmp_path / "oob_cl.bin",
        y=[1.0, 2.0, 3.0, 4.0],
        X_cols=[[0.1, 0.2, 0.3, 0.4]],
        fe1=[0, 0, 1, 1],
        fe2=[0, 1, 0, 1],
        cl=[0, 0, 1, 2],
        G1=2,
        G2=2,
        G_cl=2,
    )
    p = subprocess.run([str(exe), str(oob_cl)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} OOB cluster expected rc=4, got {p.returncode}"

    # 5) Negative outcome y < 0
    neg_y = _write_raw_bin(
        tmp_path / "neg_y.bin",
        y=[1.0, -0.5, 3.0, 4.0],
        X_cols=[[0.1, 0.2, 0.3, 0.4]],
        fe1=[0, 0, 1, 1],
        fe2=[0, 1, 0, 1],
        cl=[0, 0, 1, 1],
    )
    p = subprocess.run([str(exe), str(neg_y)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} negative y expected rc=4, got {p.returncode}"

    # 6) NaN in y and Inf in X
    nan_y = _write_raw_bin(
        tmp_path / "nan_y.bin",
        y=[1.0, float("nan"), 3.0, 4.0],
        X_cols=[[0.1, 0.2, 0.3, 0.4]],
        fe1=[0, 0, 1, 1],
        fe2=[0, 1, 0, 1],
        cl=[0, 0, 1, 1],
    )
    p = subprocess.run([str(exe), str(nan_y)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} NaN y expected rc=4, got {p.returncode}"

    inf_x = _write_raw_bin(
        tmp_path / "inf_x.bin",
        y=[1.0, 2.0, 3.0, 4.0],
        X_cols=[[0.1, float("inf"), 0.3, 0.4]],
        fe1=[0, 0, 1, 1],
        fe2=[0, 1, 0, 1],
        cl=[0, 0, 1, 1],
    )
    p = subprocess.run([str(exe), str(inf_x)], capture_output=True, text=True)
    assert p.returncode == 4, f"{exe.name} Inf X expected rc=4, got {p.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS, ids=lambda p: p.name)
def test_single_cluster_exits_cleanly(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Single active cluster (G_cl_act == 1) must exit cleanly (code 8) without div-by-zero."""
    fe1 = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    fe2 = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    y = [2.0, 4.0, 1.0, 5.0, 3.0, 6.0, 1.0, 7.0, 2.0]
    x0 = [0.2, -0.5, 1.1, -0.3, 0.7, 0.4, 0.9, -0.8, 0.1]
    cl = [0] * len(y)
    path = _write_raw_bin(tmp_path / "single_cl.bin", y, [x0], fe1, fe2, cl)
    p = subprocess.run([str(exe), str(path)], capture_output=True, text=True)
    assert p.returncode == 8, f"{exe.name} single-cluster expected rc=8, got {p.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS, ids=lambda p: p.name)
def test_collinear_singular_design_exits_cleanly(exe: pathlib.Path, tmp_path: pathlib.Path) -> None:
    """Perfectly collinear regressors (x1 = 2 * x0) must be rejected with exit code 7."""
    fe1 = [0, 0, 0, 1, 1, 1, 2, 2, 2]
    fe2 = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    y = [2.0, 4.0, 1.0, 5.0, 3.0, 6.0, 1.0, 7.0, 2.0]
    x0 = [0.2, -0.5, 1.1, -0.3, 0.7, 0.4, 0.9, -0.8, 0.1]
    x1 = [2.0 * v for v in x0]
    cl = [0, 1, 2, 0, 1, 2, 0, 1, 2]
    path = _write_raw_bin(tmp_path / "collinear.bin", y, [x0, x1], fe1, fe2, cl)
    p = subprocess.run([str(exe), str(path)], capture_output=True, text=True)
    assert p.returncode == 7, f"{exe.name} collinear expected rc=7, got {p.returncode}"


@pytest.mark.parametrize("exe", ALL_BINS, ids=lambda p: p.name)
def test_regressor_driven_separation_counterexample_never_exits_zero(
    exe: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Correia-Guimaraes-Zylkin (2019) regressor-driven separation counterexample.

    Every FE1 and FE2 cell contains positive outcomes (so sep(fe) drops 0 rows), yet the
    binary regressor x_sep == 1 occurs exclusively where y == 0. Because simplex/ReLU
    checks are omitted, beta_sep -> -infinity; the kernel MUST detect the non-existent MLE
    (via eta clamp / non-convergence / singularity) and exit non-zero rather than return 0.
    """
    fe1 = [i for i in range(4) for _ in range(4)]
    fe2 = [j for _ in range(4) for j in range(4)]
    cl = [i for i in range(4) for _ in range(4)]
    # Diagonal entries (i == j) have y = 0 and x_sep = 1; off-diagonal have y > 0 and x_sep = 0
    y = [0.0 if fe1[idx] == fe2[idx] else float(3 + ((fe1[idx] + 2 * fe2[idx]) % 5)) for idx in range(16)]
    x_sep = [1.0 if fe1[idx] == fe2[idx] else 0.0 for idx in range(16)]
    x_ok = [0.1 * ((idx * 7) % 11 - 5) for idx in range(16)]

    path = _write_raw_bin(tmp_path / "reg_sep.bin", y, [x_sep, x_ok], fe1, fe2, cl)
    p = subprocess.run([str(exe), str(path)], capture_output=True, text=True)
    assert p.returncode in (7, 9, 10), (
        f"{exe.name} regressor-driven separation must exit non-zero (7/9/10), got rc={p.returncode}\n{p.stdout}"
    )
