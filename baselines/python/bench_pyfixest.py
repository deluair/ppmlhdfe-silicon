"""Python `pyfixest` (`fepois`) baseline runner for PPMLHF01 datasets."""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np
import pandas as pd
import pyfixest as pf


def load_ppmlhf01(path: pathlib.Path) -> tuple[pd.DataFrame, int, bool]:
    raw = path.read_bytes()
    magic, N, K, _G1, _G2, G3, _G_cl, _flags = struct.unpack_from("<8sQQQQQQQ", raw, 0)
    assert magic == b"PPMLHF01", f"Bad magic: {magic!r}"
    off = 64
    y = np.frombuffer(raw, dtype=np.float64, count=N, offset=off).copy()
    off += N * 8
    X = np.frombuffer(raw, dtype=np.float64, count=K * N, offset=off).reshape(K, N).copy()
    off += K * N * 8
    fe1 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).astype(np.int64)
    off += N * 4
    fe2 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).astype(np.int64)
    off += N * 4
    has_fe3 = G3 > 0
    cols: dict[str, np.ndarray] = {"y": y}
    for k in range(K):
        cols[f"x{k}"] = X[k]
    cols["fe1"] = fe1
    cols["fe2"] = fe2
    if has_fe3:
        fe3 = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).astype(np.int64)
        off += N * 4
        cols["fe3"] = fe3
    cl = np.frombuffer(raw, dtype=np.uint32, count=N, offset=off).astype(np.int64)
    cols["cl"] = cl
    return pd.DataFrame(cols), K, has_fe3


def main() -> int:
    if len(sys.argv) < 2:
        print(f"Usage: {sys.argv[0]} <dataset.bin>", file=sys.stderr)
        return 1
    path = pathlib.Path(sys.argv[1])
    df, K, has_fe3 = load_ppmlhf01(path)
    x_terms = " + ".join(f"x{k}" for k in range(K))
    fe_terms = "fe1 + fe2 + fe3" if has_fe3 else "fe1 + fe2"
    fml = f"y ~ {x_terms} | {fe_terms}"

    t0 = time.perf_counter()
    fit = pf.fepois(
        fml,
        data=df,
        vcov={"CRV1": "cl"},
        iwls_tol=1e-11,
        demeaner=pf.MapDemeaner(backend="rust"),
    )
    compute_ms = (time.perf_counter() - t0) * 1000.0

    coefs = fit.coef()
    ses = fit.se()
    print(f"N_USED={fit._N}")
    print(f"COMPUTE_MS={compute_ms:.16e}")
    for k in range(K):
        print(f"BETA_{k}={float(coefs[f'x{k}']):.16e}")
    for k in range(K):
        print(f"SE_CRV1_{k}={float(ses[f'x{k}']):.16e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
