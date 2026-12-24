#!/usr/bin/env python3
"""Generate publication-quality benchmark chart `assets/benchmark_ppmlhdfe.png`."""

from __future__ import annotations

import json
import pathlib

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
M5_JSON = REPO_ROOT / "benchmarks" / "results_apple_m5.json"
M4_JSON = REPO_ROOT / "benchmarks" / "results_stata_mm4.json"
OUT_PNG = REPO_ROOT / "assets" / "benchmark_ppmlhdfe.png"


def main() -> None:
    m5 = json.loads(M5_JSON.read_text(encoding="utf-8"))
    m4 = json.loads(M4_JSON.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "DejaVu Sans", "Arial"],
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FAFBFD",
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), dpi=220)
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.17, wspace=0.26)

    # ---------------- Panel A: Apple M4 Head-to-Head vs Actual StataNow SE ----------------
    m4_labels = [
        "USITC Gravity\n2006 (2-way)\nN=900",
        "Edge Sep+Sing\n3-way FE\nN=1,203->1,156",
        "IMF PortWatch\n2-way + Zeros\nN=80,332",
        "USITC ITPD-E 2025\n3-way Gravity\nN=225,691->197,873",
    ]
    keys = [
        "gegravity_2006",
        "edge_separation_3way",
        "portwatch_ppml_80k",
        "itpde_2025_gravity_3way",
    ]

    sil_m4 = [m4["datasets"][k]["silicon_ppmlhdfe"]["wall_ms_median"] for k in keys]
    c_m4 = [m4["datasets"][k]["c_ppmlhdfe"]["wall_ms_median"] for k in keys]
    cmt_m4 = [m4["datasets"][k]["c_ppmlhdfe_mt"]["wall_ms_median"] for k in keys]
    st_comp = [m4["datasets"][k]["stata_ppmlhdfe_default_tol1e8"]["compute_ms_median"] for k in keys]
    st_batch = [m4["datasets"][k]["stata_ppmlhdfe_default_tol1e8"]["batch_wall_ms_median"] for k in keys]

    x = np.arange(len(keys))
    w = 0.165
    b1 = ax1.bar(x - 2 * w, sil_m4, width=w, color="#0F6B5E", label="Raw ARM64 (16.25 KiB)", zorder=3)
    ax1.bar(x - 1 * w, c_m4, width=w, color="#2D8B7E", label="Matched C -O3 (1-core)", zorder=3)
    ax1.bar(x + 0 * w, cmt_m4, width=w, color="#52A89C", label="Multi-Core C -O3 (pthreads)", zorder=3)
    ax1.bar(x + 1 * w, st_comp, width=w, color="#C78B2B", label="StataNow ppmlhdfe (compute)", zorder=3)
    b5 = ax1.bar(x + 2 * w, st_batch, width=w, color="#B84A39", label="StataNow ppmlhdfe (batch)", zorder=3)

    ax1.set_yscale("log")
    ax1.set_ylim(1.5, 45000)
    ax1.set_xticks(x)
    ax1.set_xticklabels(m4_labels, fontsize=8.5, color="#1E293B")
    ax1.set_ylabel("Wall-Clock Latency (ms, log scale — lower is faster)", fontsize=9.5, color="#1E293B")
    ax1.set_title(
        "A. Head-to-Head on Apple M4 vs. Actual StataNow SE (ppmlhdfe 2.3.3)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=7.6, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    for i, (r1, r5) in enumerate(zip(b1, b5)):
        speedup = st_batch[i] / sil_m4[i]
        y_top = max(st_batch[i], sil_m4[i]) * 1.28
        ax1.text(
            x[i],
            y_top,
            f"{speedup:.1f}x vs Stata",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#0F6B5E",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#ECFDF5", edgecolor="#0F6B5E", lw=0.7),
        )
        ax1.text(
            r1.get_x() + r1.get_width() / 2,
            sil_m4[i] * 0.85,
            f"{sil_m4[i]:.0f}" if sil_m4[i] >= 10 else f"{sil_m4[i]:.1f}",
            ha="center",
            va="top",
            fontsize=6.8,
            color="#FFFFFF",
            fontweight="bold",
            rotation=90 if sil_m4[i] >= 50 else 0,
        )

    # ---------------- Panel B: Apple M5 End-to-End vs Python pyfixest & Peak RAM ----------------
    sil_m5 = [m5["datasets"][k]["silicon_ppmlhdfe"]["wall_ms_median"] for k in keys]
    c_m5 = [m5["datasets"][k]["c_ppmlhdfe"]["wall_ms_median"] for k in keys]
    cmt_m5 = [m5["datasets"][k]["c_ppmlhdfe_mt"]["wall_ms_median"] for k in keys]
    pyf_m5 = [m5["datasets"][k]["pyfixest"]["wall_ms_median"] for k in keys]

    w2 = 0.20
    ax2.bar(x - 1.5 * w2, sil_m5, width=w2, color="#0F6B5E", label="Raw ARM64 (16.25 KiB)", zorder=3)
    ax2.bar(x - 0.5 * w2, c_m5, width=w2, color="#2D8B7E", label="Matched C -O3 (1-core)", zorder=3)
    ax2.bar(x + 0.5 * w2, cmt_m5, width=w2, color="#52A89C", label="Multi-Core C -O3 (pthreads)", zorder=3)
    ax2.bar(x + 1.5 * w2, pyf_m5, width=w2, color="#4C6A78", label="Python pyfixest 0.70.1 (fepois)", zorder=3)

    ax2.set_yscale("log")
    ax2.set_ylim(1.5, 45000)
    ax2.set_xticks(x)
    ax2.set_xticklabels(m4_labels, fontsize=8.5, color="#1E293B")
    ax2.set_ylabel("End-to-End Wall-Clock Latency (ms, log scale)", fontsize=9.5, color="#1E293B")
    ax2.set_title(
        "B. Apple M5 End-to-End vs. Matched C & Python pyfixest (tol=1e-11)",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.grid(axis="y", linestyle="--", alpha=0.45, color="#94A3B8", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", fontsize=7.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")

    for i in range(len(keys)):
        ratio = pyf_m5[i] / sil_m5[i]
        y_top = max(pyf_m5[i], sil_m5[i]) * 1.28
        ax2.text(
            x[i],
            y_top,
            f"{ratio:.1f}x vs pyfixest",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#F1F5F9", edgecolor="#4C6A78", lw=0.7),
        )

    fig.suptitle(
        "ppmlhdfe-silicon: Structural Gravity 2-Way & 3-Way PPML-HDFE in 16.25 KiB of Raw ARM64 + NEON",
        fontsize=12.8,
        fontweight="bold",
        color="#0F172A",
        y=0.955,
    )
    fig.text(
        0.5,
        0.90,
        "Verified to betas < 3e-13, SEs < 4e-9 rel. err. vs live StataNow SE ppmlhdfe 2.3.3 "
        "(zero compiler, zero libc/libm calls, direct XNU svc #0x80)",
        ha="center",
        fontsize=9.3,
        color="#475569",
    )
    fig.text(
        0.5,
        0.025,
        "Sources: USITC ITPD-E Release 2025 (225,691 rows, 49,932 3-way FEs, 27,818 sep/singleton drops), "
        "IMF PortWatch (80,332 rows, 2,606 zeros), USITC gegravity 2006. Measured via /usr/bin/time -l.",
        ha="center",
        fontsize=7.8,
        color="#64748B",
    )

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=220)
    print(f"Saved {OUT_PNG}")


if __name__ == "__main__":
    main()
