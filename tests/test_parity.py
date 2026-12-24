"""Parity Class B verification: Raw ARM64 vs StataNow SE ppmlhdfe 2.3.3 vs Matched C -O3."""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SILICON_BIN = REPO_ROOT / "build" / "silicon_ppmlhdfe"
C_BIN = REPO_ROOT / "build" / "c_ppmlhdfe"
C_MT_BIN = REPO_ROOT / "build" / "c_ppmlhdfe_mt"
MANIFEST = json.loads((REPO_ROOT / "data" / "manifest.json").read_text(encoding="utf-8"))

SCI_17_RE = re.compile(r"^-?\d\.\d{16}e[+-]\d{2,3}$")
REL_TOL = 1e-8  # Parity Class B threshold with tightened IRLS/HDFE tolerances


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


@pytest.mark.parametrize("entry", MANIFEST["files"], ids=lambda e: pathlib.Path(e["file"]).stem)
def test_silicon_matches_stata_ppmlhdfe_and_c_baseline(entry: dict) -> None:
    bin_path = REPO_ROOT / entry["file"]
    ref = entry["reference_stata_ppmlhdfe"]
    K = int(entry["K"])

    sil, sil_raw = _run_and_parse(SILICON_BIN, bin_path)
    c_res, _ = _run_and_parse(C_BIN, bin_path)
    cmt_res, _ = _run_and_parse(C_MT_BIN, bin_path)

    # 1) Verify 17-significant-digit scientific formatting on stdout
    for key in ["LOG_LIK", "DEVIANCE", "COMPUTE_MS"] + [f"BETA_{k}" for k in range(K)] + [
        f"SE_CRV1_{k}" for k in range(K)
    ] + [f"SE_HC1_{k}" for k in range(K)]:
        assert SCI_17_RE.match(sil_raw[key]), f"{key}={sil_raw[key]!r} is not 17-digit scientific format"

    # 2) Exact sample size, separation drops, and cluster counts vs Stata ppmlhdfe 2.3.3
    assert int(sil["N_USED"]) == int(ref["N_USED"])
    assert int(sil["G_CL_ACTIVE"]) == int(ref["N_CLUST"])
    assert int(c_res["N_USED"]) == int(ref["N_USED"])
    assert int(cmt_res["N_USED"]) == int(ref["N_USED"])

    # 3) Parity Class B (< 1e-8 relative error) on beta, CRV1 SE, HC1 SE, log-likelihood, deviance
    for k in range(K):
        b_ref = float(ref["betas"][k])
        se_crv_ref = float(ref["se_crv1"][k])
        se_hc1_ref = float(ref["se_hc1"][k])

        assert _rel_err(sil[f"BETA_{k}"], b_ref) < REL_TOL, (
            f"BETA_{k}: silicon={sil[f'BETA_{k}']} vs stata={b_ref}"
        )
        assert _rel_err(sil[f"SE_CRV1_{k}"], se_crv_ref) < REL_TOL, (
            f"SE_CRV1_{k}: silicon={sil[f'SE_CRV1_{k}']} vs stata={se_crv_ref}"
        )
        assert _rel_err(sil[f"SE_HC1_{k}"], se_hc1_ref) < REL_TOL, (
            f"SE_HC1_{k}: silicon={sil[f'SE_HC1_{k}']} vs stata={se_hc1_ref}"
        )
        # Cross-check matched C & multi-core C against silicon
        assert _rel_err(sil[f"BETA_{k}"], c_res[f"BETA_{k}"]) < 1e-10
        assert _rel_err(sil[f"SE_CRV1_{k}"], c_res[f"SE_CRV1_{k}"]) < 1e-10
        assert _rel_err(c_res[f"BETA_{k}"], cmt_res[f"BETA_{k}"]) < 1e-12

    assert _rel_err(sil["LOG_LIK"], float(ref["log_lik"])) < REL_TOL
    assert _rel_err(sil["DEVIANCE"], float(ref["deviance"])) < REL_TOL
    assert math.isfinite(sil["COMPUTE_MS"]) and sil["COMPUTE_MS"] > 0.0
