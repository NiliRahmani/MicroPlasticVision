"""
evaluate_degradation.py
=======================
Aggregate the per-particle metrics from the BEFORE and AFTER states and produce
a clean, publication-grade comparison figure plus a summary statistics table.

It quantifies exactly what the 2024 electron-tomography study described only
qualitatively: that degraded particles are *smaller*, *more irregular / rougher*,
*less circular*, and *more porous / hollow*.

Two ways to run
---------------
1. End-to-end from image folders (segments internally):

       python src/evaluate_degradation.py --before-dir data/synthetic/before \
           --after-dir data/synthetic/after --outfig results/degradation_report.png \
           --outcsv results/summary_stats.csv

2. From pre-computed metric CSVs (e.g. produced by segment_and_quantify.py):

       python src/evaluate_degradation.py --before-csv results/before_metrics.csv \
           --after-csv results/after_metrics.csv
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from segment_and_quantify import analyze_image, set_global_seed, SEED

sns.set_theme(style="whitegrid", context="talk")
PALETTE = {"before": "#4C72B0", "after": "#C44E52"}

# (column, human label, unit) for the panels we plot.
METRICS = [
    ("equivalent_diameter_px", "Equivalent diameter", "px"),
    ("circularity", "Circularity", "4πA/P²"),
    ("roughness_fft", "Edge roughness (FFT)", "high-freq energy"),
    ("porosity", "Porosity", "void fraction"),
]


def metrics_from_folder(folder: str, state: str, pixel_size_um=None,
                        min_area: int = 150) -> pd.DataFrame:
    exts = ("*.png", "*.tif", "*.tiff", "*.jpg", "*.jpeg")
    paths = sorted(sum([glob.glob(os.path.join(folder, e)) for e in exts], []))
    frames = []
    for path in paths:
        _, df, _ = analyze_image(path, pixel_size_um=pixel_size_um, min_area=min_area)
        df.insert(0, "image", os.path.basename(path))
        frames.append(df)
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out["state"] = state
    print(f"{state}: {len(out)} particles from {len(paths)} images")
    return out


def summary_table(data: pd.DataFrame) -> pd.DataFrame:
    """Mean / median / std per state for each metric, plus % change of the mean."""
    cols = [c for c, _, _ in METRICS if c in data.columns]
    agg = data.groupby("state")[cols].agg(["mean", "median", "std"])
    rows = []
    for col in cols:
        b = agg.loc["before", col] if "before" in agg.index else np.nan
        a = agg.loc["after", col] if "after" in agg.index else np.nan
        pct = (100 * (a["mean"] - b["mean"]) / b["mean"]
               if np.all(np.isfinite([a["mean"], b["mean"]])) and b["mean"] else np.nan)
        rows.append({
            "metric": col,
            "before_mean": b["mean"], "after_mean": a["mean"],
            "before_median": b["median"], "after_median": a["median"],
            "pct_change_mean": pct,
        })
    return pd.DataFrame(rows)


def make_figure(data: pd.DataFrame, outfig: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    for ax, (col, label, unit) in zip(axes.ravel(), METRICS):
        if col not in data.columns:
            ax.set_visible(False)
            continue
        for state in ("before", "after"):
            sub = data.loc[data["state"] == state, col].dropna()
            if sub.empty:
                continue
            sns.histplot(sub, ax=ax, stat="density", bins=25, kde=True,
                         color=PALETTE[state], alpha=0.45, label=state,
                         edgecolor="none")
            ax.axvline(sub.mean(), color=PALETTE[state], ls="--", lw=2)
        ax.set_title(label, fontsize=16, weight="bold")
        ax.set_xlabel(f"{label} ({unit})", fontsize=12)
        ax.set_ylabel("Density", fontsize=12)
        ax.legend(title="State", frameon=False, fontsize=11)

    fig.suptitle("Automated quantification of microplastic degradation\n"
                 "(before vs. after photocatalytic treatment)",
                 fontsize=19, weight="bold", y=0.99)
    fig.text(0.5, 0.005,
             "MicroPlastic-Vision  |  automated segmentation + morphometrics  |  "
             "dashed lines = distribution means",
             ha="center", fontsize=10, style="italic", color="#555")
    fig.tight_layout(rect=[0, 0.02, 1, 0.96])
    os.makedirs(os.path.dirname(outfig) or ".", exist_ok=True)
    fig.savefig(outfig, dpi=200, bbox_inches="tight")
    print(f"Saved figure -> {os.path.abspath(outfig)}")


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate + visualize degradation metrics.")
    p.add_argument("--before-dir")
    p.add_argument("--after-dir")
    p.add_argument("--before-csv")
    p.add_argument("--after-csv")
    p.add_argument("--outfig", default="results/degradation_report.png")
    p.add_argument("--outcsv", default="results/summary_stats.csv")
    p.add_argument("--particles-csv", default="results/all_particles.csv",
                   help="combined per-particle table written for reproducibility")
    p.add_argument("--pixel-size-um", type=float, default=None)
    p.add_argument("--min-area", type=int, default=150)
    p.add_argument("--seed", type=int, default=SEED,
                   help="global RNG seed for fully reproducible runs")
    args = p.parse_args()

    set_global_seed(args.seed)

    if args.before_dir and args.after_dir:
        before = metrics_from_folder(args.before_dir, "before",
                                     args.pixel_size_um, args.min_area)
        after = metrics_from_folder(args.after_dir, "after",
                                    args.pixel_size_um, args.min_area)
    elif args.before_csv and args.after_csv:
        before = pd.read_csv(args.before_csv); before["state"] = "before"
        after = pd.read_csv(args.after_csv); after["state"] = "after"
    else:
        raise SystemExit("Provide either --before-dir/--after-dir or "
                         "--before-csv/--after-csv.")

    data = pd.concat([before, after], ignore_index=True)
    if data.empty:
        raise SystemExit("No particles found -- check your inputs.")

    os.makedirs(os.path.dirname(args.particles_csv) or ".", exist_ok=True)
    data.to_csv(args.particles_csv, index=False)

    stats = summary_table(data)
    stats.to_csv(args.outcsv, index=False)
    print("\n=== Degradation summary (mean values) ===")
    print(stats.to_string(index=False))

    make_figure(data, args.outfig)


if __name__ == "__main__":
    main()
