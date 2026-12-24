#!/usr/bin/env python3
"""Build real primary-source trade PPML-HDFE datasets in PPMLHF01 binary format + SHA-256 manifest.

Datasets produced in `data/`:
  1. gegravity_2006.bin           — USITC / Yotov et al. (2016) 2006 2-way structural gravity (N=900)
  2. portwatch_ppml_80k.bin       — IMF PortWatch 2019-2026 daily maritime flows, 2-way FE + 2,606 zeros (N=80,332)
  3. itpde_2025_gravity_3way.bin  — USITC ITPD-E Release 2025 goods flows, 3-way gravity FE (49,932 FEs, N=225,691)
  4. edge_separation_3way.bin     — Deterministic 3-way FE separation (sep(fe)) + cascading singleton edge fixture

Optionally exports Stata `.dta` files to `--export-dta-dir` for live StataNow SE `ppmlhdfe 2.3.3` verification.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import struct
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MAGIC = b"PPMLHF01"

GEGRAVITY_CSV = pathlib.Path(
    os.environ.get("PPML_GEGRAVITY_CSV", "raw_sources/gegravity_sample_2006.csv")
)
PORTWATCH_PARQUET = pathlib.Path(
    os.environ.get("PPML_PORTWATCH_PARQUET", "raw_sources/portwatch_chokepoints_daily.parquet")
)
ITPDE_PARQUET = pathlib.Path(
    os.environ.get("PPML_ITPDE_PARQUET", "raw_sources/goods_flows_2003_2007_2011_2015_2019.parquet")
)


def write_ppmlhf01(
    path: pathlib.Path,
    y: np.ndarray,
    X: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray,
    cl: np.ndarray,
    fe3: np.ndarray | None = None,
    flags: int = 0,
) -> dict:
    """Write a PPMLHF01 binary file and return metadata + SHA-256."""
    y = np.ascontiguousarray(y, dtype=np.float64)
    X = np.ascontiguousarray(X, dtype=np.float64)  # shape (K, N)
    fe1 = np.ascontiguousarray(fe1, dtype=np.uint32)
    fe2 = np.ascontiguousarray(fe2, dtype=np.uint32)
    cl = np.ascontiguousarray(cl, dtype=np.uint32)

    N = int(y.shape[0])
    K = int(X.shape[0])
    assert X.shape == (K, N), f"X shape {X.shape} != ({K}, {N})"
    assert fe1.shape == (N,) and fe2.shape == (N,) and cl.shape == (N,)
    assert np.all(y >= 0.0) and np.all(np.isfinite(y))
    assert np.all(np.isfinite(X))

    G1 = int(fe1.max()) + 1
    G2 = int(fe2.max()) + 1
    G_cl = int(cl.max()) + 1
    if fe3 is not None:
        fe3 = np.ascontiguousarray(fe3, dtype=np.uint32)
        assert fe3.shape == (N,)
        G3 = int(fe3.max()) + 1
    else:
        G3 = 0

    hdr = struct.pack("<8sQQQQQQQ", MAGIC, N, K, G1, G2, G3, G_cl, flags)
    parts = [hdr, y.tobytes(), X.tobytes(), fe1.tobytes(), fe2.tobytes()]
    if fe3 is not None:
        parts.append(fe3.tobytes())
    parts.append(cl.tobytes())
    raw = b"".join(parts)

    expected_size = 64 + (K + 1) * N * 8 + (4 if G3 > 0 else 3) * N * 4
    assert len(raw) == expected_size, f"{len(raw)} != {expected_size}"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return {
        "file": str(path.relative_to(REPO_ROOT)),
        "size_bytes": len(raw),
        "sha256": sha,
        "N": N,
        "K": K,
        "G1": G1,
        "G2": G2,
        "G3": G3,
        "G_cl": G_cl,
        "n_zeros": int(np.sum(y == 0.0)),
    }


def export_dta(
    out_dir: pathlib.Path,
    stem: str,
    y: np.ndarray,
    X: np.ndarray,
    fe1: np.ndarray,
    fe2: np.ndarray,
    cl: np.ndarray,
    fe3: np.ndarray | None = None,
) -> pathlib.Path:
    """Export exact FP64 + int32 dataset to Stata 14 `.dta` for live `ppmlhdfe` verification."""
    cols: dict[str, np.ndarray] = {"y": y.astype(np.float64)}
    for k in range(X.shape[0]):
        cols[f"x{k}"] = X[k].astype(np.float64)
    cols["fe1"] = fe1.astype(np.int32)
    cols["fe2"] = fe2.astype(np.int32)
    if fe3 is not None:
        cols["fe3"] = fe3.astype(np.int32)
    cols["cl"] = cl.astype(np.int32)
    df = pd.DataFrame(cols)
    out_dir.mkdir(parents=True, exist_ok=True)
    dta_path = out_dir / f"{stem}.dta"
    df.to_stata(dta_path, write_index=False, version=118)
    return dta_path


def _raw_file_receipt(path: pathlib.Path) -> dict:
    """Return filename, size, and SHA-256 digest of a raw source file for provenance."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {
        "raw_filename": path.name,
        "raw_size_bytes": path.stat().st_size,
        "raw_sha256": h.hexdigest(),
    }


def _factorize_sorted(series: pd.Series) -> np.ndarray:
    codes, _ = pd.factorize(series, sort=True)
    return codes.astype(np.uint32)


def build_gegravity(dta_dir: pathlib.Path | None) -> dict:
    df = pd.read_csv(GEGRAVITY_CSV)
    # Undirected bilateral pair cluster so (i,j) and (j,i) share a cluster
    pair_undir = np.where(
        df["exporter"] <= df["importer"],
        df["exporter"] + "_" + df["importer"],
        df["importer"] + "_" + df["exporter"],
    )
    y = df["trade"].to_numpy(dtype=np.float64)
    X = np.vstack(
        [
            df["pta"].to_numpy(dtype=np.float64),
            df["contiguity"].to_numpy(dtype=np.float64),
            df["common_language"].to_numpy(dtype=np.float64),
            df["lndist"].to_numpy(dtype=np.float64),
            df["international"].to_numpy(dtype=np.float64),
        ]
    )
    fe1 = _factorize_sorted(df["exporter"])
    fe2 = _factorize_sorted(df["importer"])
    cl = _factorize_sorted(pd.Series(pair_undir))

    meta = write_ppmlhf01(DATA_DIR / "gegravity_2006.bin", y, X, fe1, fe2, cl, fe3=None)
    meta["source"] = (
        "USITC / Yotov, Piermartini, Monteiro & Larch (2016) Structural Gravity Sample (2006): "
        "30 economies, 900 directed flows, 2-way exporter + importer FE, undirected pair cluster"
    )
    meta["covariates"] = ["pta", "contiguity", "common_language", "lndist", "international"]
    meta["outcome"] = "trade (millions USD)"
    meta["raw_provenance"] = _raw_file_receipt(GEGRAVITY_CSV)
    if dta_dir is not None:
        export_dta(dta_dir, "gegravity_2006", y, X, fe1, fe2, cl, fe3=None)
    return meta


def build_portwatch(dta_dir: pathlib.Path | None) -> dict:
    df = pq.read_table(PORTWATCH_PARQUET).to_pandas()
    df = df.sort_values(["portid", "date"]).reset_index(drop=True)
    # Scale capacity_tons to millions of metric tons for well-conditioned Poisson counts
    y = df["capacity_tons"].to_numpy(dtype=np.float64) / 1e6
    # Use log(1 + ship counts) for clean semi-elasticity interpretation & numeric conditioning
    X = np.vstack(
        [
            np.log1p(df["n_container"].to_numpy(dtype=np.float64)),
            np.log1p(df["n_dry_bulk"].to_numpy(dtype=np.float64)),
            np.log1p(df["n_general_cargo"].to_numpy(dtype=np.float64)),
            np.log1p(df["n_roro"].to_numpy(dtype=np.float64)),
            np.log1p(df["n_tanker"].to_numpy(dtype=np.float64)),
        ]
    )
    fe1 = _factorize_sorted(df["portid"])
    fe2 = _factorize_sorted(df["date"].astype(str))
    port_ym = df["portid"].astype(str) + "_" + df["year"].astype(str) + "_" + df["month"].astype(str)
    cl = _factorize_sorted(port_ym)

    meta = write_ppmlhf01(DATA_DIR / "portwatch_ppml_80k.bin", y, X, fe1, fe2, cl, fe3=None)
    meta["source"] = (
        "IMF PortWatch Daily Chokepoint Transits (2019-2026): 80,332 rows, 2,606 exact zeros, "
        "2-way port + calendar-date FE, port x year-month CRV1 clusters"
    )
    meta["covariates"] = [
        "ln1p_container",
        "ln1p_dry_bulk",
        "ln1p_general_cargo",
        "ln1p_roro",
        "ln1p_tanker",
    ]
    meta["outcome"] = "capacity_tons / 1e6 (million DWT)"
    meta["raw_provenance"] = _raw_file_receipt(PORTWATCH_PARQUET)
    if dta_dir is not None:
        export_dta(dta_dir, "portwatch_ppml_80k", y, X, fe1, fe2, cl, fe3=None)
    return meta


def build_itpde_3way(dta_dir: pathlib.Path | None) -> dict:
    """USITC ITPD-E Release 2025: 3-way structural gravity with time-varying international borders."""
    df = pq.read_table(ITPDE_PARQUET).to_pandas()
    df = df.sort_values(["exp_d", "imp_d", "year"]).reset_index(drop=True)
    y = df["trade"].to_numpy(dtype=np.float64)
    intl = (df["exp_d"] != df["imp_d"]).to_numpy(dtype=np.float64)
    yr = df["year"].to_numpy(dtype=np.int32)
    X = np.vstack(
        [
            intl * (yr == 2007),
            intl * (yr == 2011),
            intl * (yr == 2015),
            intl * (yr == 2019),
        ]
    ).astype(np.float64)

    ex_yr = df["exp_d"].astype(str) + "_" + df["year"].astype(str)
    im_yr = df["imp_d"].astype(str) + "_" + df["year"].astype(str)
    pair = df["exp_d"].astype(str) + "_" + df["imp_d"].astype(str)

    fe1 = _factorize_sorted(ex_yr)
    fe2 = _factorize_sorted(im_yr)
    fe3 = _factorize_sorted(pair)
    cl = fe3.copy()  # Standard structural gravity: cluster on bilateral pair (FE3 nested in cluster)

    meta = write_ppmlhf01(DATA_DIR / "itpde_2025_gravity_3way.bin", y, X, fe1, fe2, cl, fe3=fe3)
    meta["source"] = (
        "USITC ITPD-E Release 2025 (Goods Flows, 2003/2007/2011/2015/2019): 225,691 directed "
        "international + domestic trade flows (70,755 exact zeros), 3-way structural gravity FE "
        "(exporter-year + importer-year + bilateral pair; 49,932 FEs), pair-clustered CRV1 "
        "(Bergstrand-Larch-Yotov 2015 globalization border-effect trend)"
    )
    meta["covariates"] = ["intl_2007", "intl_2011", "intl_2015", "intl_2019"]
    meta["outcome"] = "trade (millions USD, incl. domestic)"
    meta["raw_provenance"] = _raw_file_receipt(ITPDE_PARQUET)
    if dta_dir is not None:
        export_dta(dta_dir, "itpde_2025_gravity_3way", y, X, fe1, fe2, cl, fe3=fe3)
    return meta


def build_edge_separation_3way(dta_dir: pathlib.Path | None) -> dict:
    """Deterministic 3-way FE edge fixture with exact sep(fe) all-zero cells + cascading singletons."""
    rng = np.random.default_rng(20261224)
    # 12 exporters x 12 importers x 5 years (exclude domestic i==j -> 12*11*5 = 660 base obs)
    # Wait: make it 16 exporters x 16 importers x 5 years (16*15*5 = 1200 obs)
    n_c = 16
    n_t = 5
    rows_ex, rows_im, rows_t = [], [], []
    for t in range(n_t):
        for i in range(n_c):
            for j in range(n_c):
                if i == j:
                    continue
                rows_ex.append(i)
                rows_im.append(j)
                rows_t.append(t)
    ex = np.array(rows_ex, dtype=np.int32)
    im = np.array(rows_im, dtype=np.int32)
    yr = np.array(rows_t, dtype=np.int32)
    N = len(ex)

    fe1 = (ex * n_t + yr).astype(np.uint32)  # exporter-year (80 levels)
    fe2 = (im * n_t + yr).astype(np.uint32)  # importer-year (80 levels)
    # Dense pair IDs 0..239
    pair_key = pd.Series([f"{i}_{j}" for i, j in zip(ex, im)])
    fe3 = _factorize_sorted(pair_key)
    cl = fe3.copy()

    # Covariates (time-varying bilateral)
    x0 = rng.normal(0.0, 1.0, size=N)
    x1 = rng.normal(0.0, 0.8, size=N)
    x2 = rng.uniform(-1.0, 1.0, size=N)
    X = np.vstack([x0, x1, x2])

    # True DGP with moderate Poisson counts + genuine non-separated zeros
    a1 = rng.normal(0.0, 0.35, size=int(fe1.max()) + 1)
    a2 = rng.normal(0.0, 0.35, size=int(fe2.max()) + 1)
    a3 = rng.normal(0.0, 0.45, size=int(fe3.max()) + 1)
    eta = 0.8 + 0.45 * x0 - 0.35 * x1 + 0.25 * x2 + a1[fe1] + a2[fe2] + a3[fe3]
    y = rng.poisson(np.exp(eta)).astype(np.float64)

    # Inject exact separation cases:
    # 1) All-zero exporter-year cell (fe1 == 0): 15 rows separated by FE1
    y[fe1 == 0] = 0.0
    # 2) All-zero importer-year cell (fe2 == 7): 15 rows separated by FE2
    y[fe2 == 7] = 0.0
    # 3) Three all-zero bilateral pairs (fe3 in {10, 25, 42}): 15 rows separated by FE3
    y[np.isin(fe3, [10, 25, 42])] = 0.0
    # 4) Keep 40 scattered non-separated zeros where y==0 inside active positive cells
    scatter_idx = rng.choice(np.where(y > 0)[0], size=40, replace=False)
    y[scatter_idx] = 0.0

    # 5) Append 3 cascading-singleton rows (a brand-new exporter-year & pair chain)
    g1_new = int(fe1.max()) + 1
    g2_new = int(fe2.max()) + 1
    g3_new = int(fe3.max()) + 1
    extra_fe1 = np.array([g1_new, g1_new, g1_new + 1], dtype=np.uint32)
    extra_fe2 = np.array([g2_new, g2_new + 1, g2_new + 1], dtype=np.uint32)
    extra_fe3 = np.array([g3_new, g3_new, g3_new + 1], dtype=np.uint32)
    extra_cl = extra_fe3.copy()
    extra_y = np.array([5.0, 7.0, 3.0], dtype=np.float64)
    extra_X = rng.normal(0.0, 1.0, size=(3, 3))

    y = np.concatenate([y, extra_y])
    X = np.hstack([X, extra_X])
    fe1 = np.concatenate([fe1, extra_fe1])
    fe2 = np.concatenate([fe2, extra_fe2])
    fe3 = np.concatenate([fe3, extra_fe3])
    cl = np.concatenate([cl, extra_cl])

    meta = write_ppmlhf01(DATA_DIR / "edge_separation_3way.bin", y, X, fe1, fe2, cl, fe3=fe3)
    meta["source"] = (
        "Deterministic 3-way PPML-HDFE verification fixture: all-zero FE cells across FE1/FE2/FE3 "
        "(exact sep(fe) separation), scattered non-separated zeros, and cascading singletons"
    )
    meta["covariates"] = ["x0", "x1", "x2"]
    meta["outcome"] = "y (Poisson count)"
    if dta_dir is not None:
        export_dta(dta_dir, "edge_separation_3way", y, X, fe1, fe2, cl, fe3=fe3)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-dta-dir", type=pathlib.Path, default=None)
    args = ap.parse_args()

    entries = [
        build_gegravity(args.export_dta_dir),
        build_portwatch(args.export_dta_dir),
        build_itpde_3way(args.export_dta_dir),
        build_edge_separation_3way(args.export_dta_dir),
    ]

    manifest_path = DATA_DIR / "manifest.json"
    existing: dict[str, tuple[str, dict]] = {}
    if manifest_path.is_file():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for item in old.get("files", []):
            if "reference_stata_ppmlhdfe" in item and "sha256" in item:
                existing[item["file"]] = (item["sha256"], item["reference_stata_ppmlhdfe"])

    for item in entries:
        if item["file"] in existing:
            old_sha, old_ref = existing[item["file"]]
            if item["sha256"] == old_sha:
                item["reference_stata_ppmlhdfe"] = old_ref
            else:
                print(
                    f"WARNING: {item['file']} SHA-256 changed ({old_sha[:12]} -> {item['sha256'][:12]}); "
                    "dropping stale reference_stata_ppmlhdfe — re-run Stata verification.",
                    file=sys.stderr,
                )

    manifest = {
        "format": "PPMLHF01",
        "description": (
            "Primary-source trade datasets + deterministic 3-way separation fixture for "
            "structural gravity PPML-HDFE verification against StataNow SE ppmlhdfe 2.3.3"
        ),
        "files": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    for e in entries:
        print(
            f"Built {e['file']}: N={e['N']:,} K={e['K']} "
            f"G=({e['G1']},{e['G2']},{e['G3']}) G_cl={e['G_cl']} "
            f"zeros={e['n_zeros']:,} bytes={e['size_bytes']:,} sha256={e['sha256'][:12]}..."
        )


if __name__ == "__main__":
    sys.exit(main())
