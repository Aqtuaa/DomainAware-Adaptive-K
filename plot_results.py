#!/usr/bin/env python3
"""Generate the 6 publication figures for Chapter 4 from a completed run directory.

Figures generated into `<out>/figures/`:
  1. fig1_sq_histogram.png        - Histogram of selected tool count |S(q)|
  2. fig2_sq_vs_domains.png       - |S(q)| vs number of true domains
  3. fig3_success_by_task_type.png - Task success rate by domain group & #domains
  4. fig4_latency_boxplot.png     - Boxplot of retrieval, agent, and total latency
  5. fig5_failure_categories.png  - Bar chart of failure categories across all tasks
  6. fig6_param_sensitivity.png   - Parameter sensitivity heatmap/curves from grid_offline_validation.csv

Usage:
  python plot_results.py --out runs/final_study_01
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adak.evaluate import _with_derived_agent_latency, build_failure_analysis


def generate_figures(out_dir: str, fig_dir: str | None = None) -> list[Path]:
    out = Path(out_dir)
    figs = Path(fig_dir) if fig_dir else (out / "figures")
    figs.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    task_csv = out / "test_task_level.csv"
    logs_jsonl = out / "test_logs.jsonl"
    if task_csv.is_file():
        df = pd.read_csv(task_csv)
    elif logs_jsonl.is_file():
        df = pd.read_json(logs_jsonl, lines=True)
    else:
        df = None

    if df is not None and not df.empty:
        _, df, _ = build_failure_analysis(df)
        df = _with_derived_agent_latency(df)

        # 1. Histogram |S(q)|
        fig, ax = plt.subplots(figsize=(6.5, 4))
        vals = pd.to_numeric(df["n_tools"], errors="coerce").dropna()
        bins = np.arange(int(vals.min()) - 0.5, int(vals.max()) + 1.5, 1.0)
        ax.hist(vals, bins=bins, edgecolor="black", alpha=0.8)
        ax.axvline(vals.mean(), color="red", linestyle="--", label=f"Mean = {vals.mean():.2f}")
        ax.set_xlabel("Selected Tool Count |S(q)|")
        ax.set_ylabel("Number of Tasks")
        ax.set_title("Distribution of Selected Tool Count |S(q)|")
        ax.legend()
        p1 = figs / "fig1_sq_histogram.png"
        fig.tight_layout()
        fig.savefig(p1, dpi=200)
        plt.close(fig)
        saved.append(p1)

        # 2. |S(q)| vs #domains
        fig, ax = plt.subplots(figsize=(6.5, 4))
        dom_counts = sorted(df["n_domains"].dropna().unique())
        grouped = [pd.to_numeric(df[df["n_domains"] == d]["n_tools"], errors="coerce").dropna().to_numpy() for d in dom_counts]
        ax.boxplot(grouped, tick_labels=[str(int(d)) for d in dom_counts], showmeans=True)
        ax.set_xlabel("Number of True Domains")
        ax.set_ylabel("Selected Tool Count |S(q)|")
        ax.set_title("Selected Tool Count |S(q)| by Number of Domains")
        p2 = figs / "fig2_sq_vs_domains.png"
        fig.tight_layout()
        fig.savefig(p2, dpi=200)
        plt.close(fig)
        saved.append(p2)

        # 3. Success rate per task type & #domains
        fig, ax = plt.subplots(figsize=(7, 4))
        ev = df[df["failure_category"] != "infra_error"].copy()
        labels, rates = [], []
        for gname, mask in [
            ("Single-domain", ev["n_domains"] == 1),
            ("Multi-domain", ev["n_domains"] > 1),
        ]:
            sub = ev[mask]
            if not sub.empty:
                labels.append(f"{gname}\n(n={len(sub)})")
                rates.append(float(sub["success"].astype(bool).mean() * 100.0))
        for d in sorted(ev["n_domains"].dropna().unique()):
            sub = ev[ev["n_domains"] == d]
            labels.append(f"{int(d)} domain(s)\n(n={len(sub)})")
            rates.append(float(sub["success"].astype(bool).mean() * 100.0))
        bars = ax.bar(labels, rates, edgecolor="black", alpha=0.85)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Task Success Rate (%)")
        ax.set_title("Task Success Rate by Task Type and Domain Count")
        for bar, r in zip(bars, rates):
            ax.text(bar.get_x() + bar.get_width() / 2, r + 1.5, f"{r:.1f}%", ha="center", va="bottom", fontsize=9)
        p3 = figs / "fig3_success_by_task_type.png"
        fig.tight_layout()
        fig.savefig(p3, dpi=200)
        plt.close(fig)
        saved.append(p3)

        # 4. Boxplot latency
        fig, ax = plt.subplots(figsize=(6.5, 4))
        lat_cols = [(c, lbl) for c, lbl in [
            ("retrieval_latency", "Retrieval"),
            ("agent_latency", "Agent"),
            ("latency", "Total"),
        ] if c in df.columns]
        lat_data = [pd.to_numeric(df[c], errors="coerce").dropna().to_numpy() for c, _ in lat_cols]
        ax.boxplot(lat_data, tick_labels=[lbl for _, lbl in lat_cols], showmeans=True)
        ax.set_ylabel("Latency (seconds)")
        ax.set_title("End-to-End Latency Breakdown Across Test Set")
        p4 = figs / "fig4_latency_boxplot.png"
        fig.tight_layout()
        fig.savefig(p4, dpi=200)
        plt.close(fig)
        saved.append(p4)

        # 5. Bar chart failure categories
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        vc = df["failure_category"].value_counts()
        cats = list(vc.index)
        cnts = [int(v) for v in vc.values]
        bars = ax.barh(cats[::-1], cnts[::-1], edgecolor="black", alpha=0.85)
        ax.set_xlabel("Number of Tasks")
        ax.set_title("Outcome & Failure Categories Across All Test Tasks")
        for bar, c in zip(bars, cnts[::-1]):
            ax.text(c + max(cnts) * 0.01, bar.get_y() + bar.get_height() / 2, f"{c} ({c/len(df)*100:.1f}%)", va="center", fontsize=9)
        ax.set_xlim(0, max(cnts) * 1.22)
        p5 = figs / "fig5_failure_categories.png"
        fig.tight_layout()
        fig.savefig(p5, dpi=200)
        plt.close(fig)
        saved.append(p5)

    # 6. Parameter sensitivity heatmap (epsilon x tau) from grid_offline_validation.csv
    grid_csv = out / "grid_offline_validation.csv"
    if grid_csv.is_file():
        gdf = pd.read_csv(grid_csv)
        piv = gdf.pivot_table(index="epsilon", columns="tau", values="write_cov", aggfunc="max")
        fig, ax = plt.subplots(figsize=(8, 4.8))
        im = ax.imshow(piv.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:.3f}" for c in piv.columns], rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:.3f}" for r in piv.index], fontsize=8)
        ax.set_xlabel("tau")
        ax.set_ylabel("epsilon")
        ax.set_title("Validation Sensitivity: Max Write-Tool Coverage (epsilon vs tau)")
        fig.colorbar(im, ax=ax, label="Write-Tool Coverage")
        p6 = figs / "fig6_param_sensitivity.png"
        fig.tight_layout()
        fig.savefig(p6, dpi=200)
        plt.close(fig)
        saved.append(p6)

    return saved


def main():
    ap = argparse.ArgumentParser(description="Generate Chapter 4 figures from a run directory.")
    ap.add_argument("--out", required=True, help="Run directory (e.g. runs/final_study_01)")
    ap.add_argument("--fig-dir", default=None, help="Optional output directory for PNGs")
    args = ap.parse_args()
    saved = generate_figures(args.out, args.fig_dir)
    for p in saved:
        print(f"Saved: {p}")
    print(f"Total figures generated: {len(saved)}")


if __name__ == "__main__":
    main()
