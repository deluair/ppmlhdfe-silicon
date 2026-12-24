#!/usr/bin/env python3
"""Run 5-way Apple Silicon benchmarks (Raw ARM64 vs C -O3 vs Multi-Core C vs pyfixest vs statsmodels).

Records both compute-only and end-to-end wall-clock latency + peak RSS via `/usr/bin/time -l`
across all 4 PPMLHF01 datasets and writes `benchmarks/results_apple_m5.json`.
"""

from __future__ import annotations

import json
import pathlib
import platform
import re
import statistics
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
BUILD_DIR = REPO_ROOT / "build"
DATA_DIR = REPO_ROOT / "data"
OUT_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"

DATASETS = [
    ("gegravity_2006", "data/gegravity_2006.bin", True),
    ("edge_separation_3way", "data/edge_separation_3way.bin", True),
    ("portwatch_ppml_80k", "data/portwatch_ppml_80k.bin", False),
    ("itpde_2025_gravity_3way", "data/itpde_2025_gravity_3way.bin", False),
]


def parse_kv(stdout: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            try:
                out[k.strip()] = float(v.strip())
            except ValueError:
                pass
    return out


def time_cmd(cmd: list[str], runs: int = 3) -> dict:
    wall_ms_list: list[float] = []
    compute_ms_list: list[float] = []
    rss_bytes_list: list[int] = []
    last_kv: dict[str, float] = {}

    for _ in range(runs):
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/time", "-l", *cmd],
            capture_output=True,
            text=True,
            check=True,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        wall_ms_list.append(wall_ms)
        kv = parse_kv(proc.stdout)
        last_kv = kv
        if "COMPUTE_MS" in kv:
            compute_ms_list.append(kv["COMPUTE_MS"])
        m = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
        if m:
            rss_bytes_list.append(int(m.group(1)))

    return {
        "runs": runs,
        "wall_ms_median": round(statistics.median(wall_ms_list), 3),
        "wall_ms_all": [round(x, 3) for x in wall_ms_list],
        "compute_ms_median": round(statistics.median(compute_ms_list), 3) if compute_ms_list else None,
        "peak_rss_mib": round(statistics.median(rss_bytes_list) / (1024 * 1024), 2) if rss_bytes_list else None,
        "parsed": {
            k: v
            for k, v in last_kv.items()
            if k in ("N_USED", "N_DROPPED", "IRLS_ITERS", "MAP_SWEEPS", "LOG_LIK", "DEVIANCE")
            or k.startswith(("BETA_", "SE_CRV1_", "SE_HC1_"))
        },
    }


def main() -> int:
    # Detect current Python interpreter (invoked inside uv run with pyfixest + statsmodels)
    py_exe = sys.executable

    chip = subprocess.run(
        ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False
    ).stdout.strip()

    results: dict = {
        "machine": platform.node(),
        "chip": chip,
        "os": platform.platform(),
        "binary_sizes_bytes": {
            "silicon_ppmlhdfe": (BUILD_DIR / "silicon_ppmlhdfe").stat().st_size,
            "c_ppmlhdfe": (BUILD_DIR / "c_ppmlhdfe").stat().st_size,
            "c_ppmlhdfe_mt": (BUILD_DIR / "c_ppmlhdfe_mt").stat().st_size,
        },
        "datasets": {},
    }

    for name, rel_path, run_statsmodels in DATASETS:
        bin_path = str(REPO_ROOT / rel_path)
        n_runs_fast = 5 if name in ("gegravity_2006", "edge_separation_3way") else 3
        print(f"Benchmarking {name}...", flush=True)
        entry: dict = {}

        entry["silicon_ppmlhdfe"] = time_cmd([str(BUILD_DIR / "silicon_ppmlhdfe"), bin_path], runs=n_runs_fast)
        entry["c_ppmlhdfe"] = time_cmd([str(BUILD_DIR / "c_ppmlhdfe"), bin_path], runs=n_runs_fast)
        entry["c_ppmlhdfe_mt"] = time_cmd([str(BUILD_DIR / "c_ppmlhdfe_mt"), bin_path], runs=n_runs_fast)

        # Warm pyfixest Numba JIT once before timing
        subprocess.run(
            [py_exe, str(REPO_ROOT / "baselines/python/bench_pyfixest.py"), bin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        entry["pyfixest"] = time_cmd(
            [py_exe, str(REPO_ROOT / "baselines/python/bench_pyfixest.py"), bin_path],
            runs=3 if name != "itpde_2025_gravity_3way" else 2,
        )

        if run_statsmodels:
            entry["statsmodels"] = time_cmd(
                [py_exe, str(REPO_ROOT / "baselines/python/bench_statsmodels.py"), bin_path],
                runs=3,
            )
        else:
            entry["statsmodels"] = {
                "skipped": True,
                "reason": "Dense FE dummy matrix exceeds practical memory/time (2,897 to 49,932 FEs)",
            }

        results["datasets"][name] = entry
        for k in ("silicon_ppmlhdfe", "c_ppmlhdfe", "c_ppmlhdfe_mt", "pyfixest"):
            e = entry[k]
            print(
                f"  {k:18s}: wall={e['wall_ms_median']:8.2f} ms  "
                f"compute={e['compute_ms_median']:8.2f} ms  rss={e['peak_rss_mib']:6.1f} MiB",
                flush=True,
            )

    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
