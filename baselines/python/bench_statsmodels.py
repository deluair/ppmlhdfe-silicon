"""Python `statsmodels` Poisson GLM (explicit FE dummies) baseline for small PPMLHF01 datasets."""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np
import pandas as pd
import statsmodels.api as sm


def load_ppmlhf01(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], np.ndarray]:
    raw = path.read_bytes()
    magic, N, K, _G1, _G2, G3, _G_cl, _flags = struct.unpack_from("<8sQQQQQQQ", raw, 0)
    assert magic == b"PPMLHF01"
    off = 64
    y = np.frombuffer(raw, dtype=np.float64, count=N, offset=off).copy()
    off += N * 8
    X = np.frombuffer(raw, dtype=np.float64, count=K * N, offset=off).reshape(K, N).T.copy()
    off += K * N * 8
    fe1 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).copy()
    off += N * 4
    fe2 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).copy()
    off += N * 4
    fes = [fe1, fe2]
    if G3 > 0:
        fe3 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).copy()
        off += N * 4
        fes.append(fe3)
    cl = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).copy()
    return y, X, fes, cl


def screen_sep_singletons(y: np.ndarray, fes: list[np.ndarray]) -> np.ndarray:
    active = np.ones(len(y), dtype=bool)
    while True:
        drop = np.zeros(len(y), dtype=bool)
        for fe in fes:
            g_max = int(fe.max()) + 1
            cnt = np.bincount(fe[active], minlength=g_max)
            sumy = np.bincount(fe[active], weights=y[active], minlength=g_max)
            bad = (sumy == 0.0) | (cnt <= 1)
            drop |= active & bad[fe]
        if not np.any(drop):
            break
        active &= ~drop
    return active


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <dataset.bin>", file=sys.stderr)
        return 1
    path = pathlib.Path(sys.argv[1])
    y, X, fes, cl = load_ppmlhf01(path)
    K = X.shape[1]

    t0 = time.perf_counter()
    active = screen_sep_singletons(y, fes)
    y_a = y[active]
    X_a = X[active]
    cl_a = cl[active]
    fe_dfs = [pd.get_dummies(fe[active], drop_first=(idx > 0), dtype=np.float64) for idx, fe in enumerate(fes)]
    design = np.hstack([X_a] + [d.to_numpy() for d in fe_dfs])

    model = sm.GLM(y_a, design, family=sm.families.Poisson())
    res = model.fit(cov_type="cluster", cov_kwds={"groups": cl_a}, tol=1e-11, maxiter=100)
    compute_ms = (time.perf_counter() - t0) * 1000.0

    print(f"N_USED={len(y_a)}")
    print(f"LOG_LIK={float(res.llf):.16e}")
    print(f"COMPUTE_MS={compute_ms:.16e}")
    for k in range(K):
        print(f"BETA_{k}={float(res.params[k]):.16e}")
    for k in range(K):
        print(f"SE_CRV1_{k}={float(res.bse[k]):.16e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
