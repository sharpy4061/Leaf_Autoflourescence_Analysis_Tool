#!/usr/bin/env python3
"""
compare_strains.py — cross-strain comparison plots for the autofluorescence
analyser.

Each strain is analysed separately by autofluorescence_analyser2.0.py, which
writes <strain>/fluorescence_results/fluorescence_results.csv. This script
gathers those per-leaf tables across strains and draws grouped comparison
charts so you can see, per channel and per metric, how each strain's Control
and Infested leaves compare side by side.

Usage
-----
    python3 compare_strains.py                       # scans "26.5 calibration images"
    python3 compare_strains.py --parent "<folder>"   # any parent of strain folders
    python3 compare_strains.py --metrics pct_cover weighted_coverage

Outputs (written to the parent folder)
--------------------------------------
    cross_strain_comparison.png   grid of grouped bar charts (metric × channel)
    cross_strain_summary.csv      tidy mean/SEM/n per (strain, condition,
                                  channel, metric)

The Control-vs-Infested significance star above each strain's bars is a
two-sided Mann-Whitney U test (non-parametric; robust to the small per-strain
leaf counts).
"""

import argparse
import glob
import sys
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

try:
    from scipy.stats import mannwhitneyu
    _HAVE_SCIPY = True
except Exception:
    _HAVE_SCIPY = False


# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_PARENT = "26.5 calibration images"
RESULTS_SUBDIR = "fluorescence_results"
RESULTS_CSV    = "fluorescence_results.csv"

# Metrics to plot (must be the suffix after "<channel>__" in the CSV) and their
# human-readable axis labels. Each label carries its UNIT in parentheses so the
# y-axis reads as a proper quantity:
#   pct_cover         — % of leaf pixels above the low threshold      → %
#   weighted_coverage — integrated excess / (area × max excess) ×100  → % of max
#   p95/mean intensity— background-subtracted grey value (16-bit TIFF)→ grey value
METRIC_LABELS = {
    "pct_cover":            "Leaf area covered (%)",
    "weighted_coverage":    "Weighted coverage (% of max)",
    "p95_intensity":        "95th-percentile intensity (grey value)",
    "mean_fluor_intensity": "Mean signal intensity (grey value)",
}
# Bottom intensity row removed by default — the two coverage metrics carry the
# Control-vs-Infested story; add "p95_intensity" back via --metrics if wanted.
DEFAULT_METRICS = ["pct_cover", "weighted_coverage"]

# Channel display order and bar colours per condition.
CHANNEL_ORDER = ["DyLight 488", "SYPRO Ruby", "IRDye 800CW"]
CONDITION_COLOURS = {"control": "#4c8eda", "infested": "#e05c5c"}
CONDITION_ORDER = ["control", "infested"]


def load_long(strain_csvs: dict[str, str],
              metrics: list[str]) -> pd.DataFrame:
    """Load every strain CSV and melt to long format:
    columns = strain, condition, leaf_number, channel, metric, value."""
    rows = []
    for strain, path in strain_csvs.items():
        df = pd.read_csv(path)
        if "condition" not in df.columns:
            continue
        for col in df.columns:
            if "__" not in col:
                continue
            channel, metric = col.split("__", 1)
            if metric not in metrics:
                continue
            for _, r in df[["condition", "leaf_number", col]].dropna().iterrows():
                rows.append({
                    "strain":    strain,
                    "condition": str(r["condition"]).strip().lower(),
                    "leaf_number": r["leaf_number"],
                    "channel":   channel,
                    "metric":    metric,
                    "value":     float(r[col]),
                })
    return pd.DataFrame(rows)


def significance_star(p: float) -> str:
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"


def summarise(long_df: pd.DataFrame) -> pd.DataFrame:
    """Mean / SEM / n per (strain, condition, channel, metric)."""
    g = long_df.groupby(["strain", "condition", "channel", "metric"])["value"]
    out = g.agg(["mean", "std", "count"]).reset_index()
    out["sem"] = out["std"] / np.sqrt(out["count"].clip(lower=1))
    return out


def plot_grid(long_df: pd.DataFrame,
              metrics: list[str],
              out_path: str) -> None:
    strains = sorted(long_df["strain"].unique())
    channels = [c for c in CHANNEL_ORDER if c in set(long_df["channel"])]
    channels += [c for c in sorted(long_df["channel"].unique()) if c not in channels]

    n_rows, n_cols = len(metrics), len(channels)
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(4.6 * n_cols, 3.6 * n_rows),
        squeeze=False,
    )

    x = np.arange(len(strains))
    bar_w = 0.38

    for ri, metric in enumerate(metrics):
        for ci, channel in enumerate(channels):
            ax = axes[ri][ci]
            sub = long_df[(long_df["metric"] == metric) &
                          (long_df["channel"] == channel)]
            for k, cond in enumerate(CONDITION_ORDER):
                means, sems = [], []
                for s in strains:
                    vals = sub[(sub["strain"] == s) &
                               (sub["condition"] == cond)]["value"].values
                    means.append(np.mean(vals) if len(vals) else np.nan)
                    sems.append(np.std(vals) / np.sqrt(len(vals))
                                if len(vals) > 1 else 0.0)
                offset = (k - 0.5) * bar_w
                ax.bar(x + offset, means, bar_w, yerr=sems, capsize=3,
                       color=CONDITION_COLOURS.get(cond, "#888"),
                       edgecolor="black", linewidth=0.5,
                       label=cond.capitalize())

            # Significance bracket (Control vs Infested) per strain. The bracket
            # spans this strain's two bars so it is unambiguous *what* the star
            # compares; the star sits centred above the bracket.
            if _HAVE_SCIPY:
                # Subplot-wide reference for tick height / headroom.
                bar_tops = []
                for s in strains:
                    for cond in CONDITION_ORDER:
                        v = sub[(sub["strain"] == s) &
                                (sub["condition"] == cond)]["value"].values
                        if len(v):
                            bar_tops.append(np.mean(v) +
                                            (np.std(v)/np.sqrt(len(v)) if len(v) > 1 else 0.0))
                data_max = max(bar_tops) if bar_tops else 1.0
                tick = data_max * 0.025

                for xi, s in enumerate(strains):
                    c_vals = sub[(sub["strain"] == s) &
                                 (sub["condition"] == "control")]["value"].values
                    i_vals = sub[(sub["strain"] == s) &
                                 (sub["condition"] == "infested")]["value"].values
                    if len(c_vals) >= 2 and len(i_vals) >= 2:
                        try:
                            _, p = mannwhitneyu(c_vals, i_vals, alternative="two-sided")
                            star = significance_star(p)
                        except ValueError:
                            star = ""
                        if star:
                            c_top = np.mean(c_vals) + np.std(c_vals)/np.sqrt(max(len(c_vals),1))
                            i_top = np.mean(i_vals) + np.std(i_vals)/np.sqrt(max(len(i_vals),1))
                            y = np.nanmax([c_top, i_top]) * 1.05 + tick
                            x_c = xi - 0.5 * bar_w   # control bar centre
                            x_i = xi + 0.5 * bar_w   # infested bar centre
                            # ⊓-shaped bracket joining the two bars.
                            ax.plot([x_c, x_c, x_i, x_i],
                                    [y, y + tick, y + tick, y],
                                    lw=1.0, color="black", clip_on=False)
                            ax.text(xi, y + tick, star,
                                    ha="center", va="bottom", fontsize=9,
                                    color="black")

                # Headroom so the tallest bracket/star isn't clipped.
                ax.set_ylim(top=data_max * 1.28)

            ax.set_xticks(x)
            ax.set_xticklabels(strains, rotation=20, ha="right", fontsize=9)
            if ci == 0:
                ax.set_ylabel(METRIC_LABELS.get(metric, metric), fontsize=9)
            if ri == 0:
                ax.set_title(channel, fontsize=11, fontweight="bold")
            ax.grid(axis="y", alpha=0.25)

    handles = [Patch(facecolor=CONDITION_COLOURS[c], edgecolor="black",
                     label=c.capitalize()) for c in CONDITION_ORDER]
    # Legend below the title bar, centred, so it never collides with the title.
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=True,
               bbox_to_anchor=(0.5, -0.015))
    fig.suptitle(
        "Cross-strain comparison — Control vs Infested  (bars = mean ± SEM)\n"
        "Bracket = Control vs Infested within a strain "
        "(Mann-Whitney U):  ns  ·  * p<0.05  ·  ** p<0.01  ·  *** p<0.001  ·  "
        "**** p<1e-4",
        fontsize=10, y=0.998)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _strain_name_for_csv(path: str) -> str:
    """Derive a strain/label from a results CSV path:
    .../<strain>/fluorescence_results/fluorescence_results.csv -> <strain>.
    Falls back to the file's own stem if the layout differs."""
    parent = os.path.dirname(path)                       # .../fluorescence_results
    if os.path.basename(parent) == RESULTS_SUBDIR:
        return os.path.basename(os.path.dirname(parent))  # the strain folder
    grand = os.path.basename(os.path.dirname(parent))
    return grand or os.path.splitext(os.path.basename(path))[0]


def find_csvs_recursive(root_dir: str) -> dict[str, str]:
    """Find every results CSV anywhere under root_dir and label each by its
    strain folder. Works whether you pick the parent-of-strains folder OR a
    single strain folder."""
    out: dict[str, str] = {}
    pattern = os.path.join(root_dir, "**", RESULTS_SUBDIR, RESULTS_CSV)
    for path in sorted(glob.glob(pattern, recursive=True)):
        label = _strain_name_for_csv(path)
        base = label; k = 2
        while label in out:
            label = f"{base} ({k})"; k += 1
        out[label] = path
    # Also accept the case where root_dir is itself a strain folder.
    direct = os.path.join(root_dir, RESULTS_SUBDIR, RESULTS_CSV)
    if os.path.isfile(direct):
        out.setdefault(_strain_name_for_csv(direct), direct)
    return out


def pick_folder_gui() -> dict[str, str]:
    """Open a FOLDER dialog (like the analyser's image-folder picker): you pick
    the dataset folder and it auto-discovers every strain's results CSV under
    it. Returns {label: csv_path}. Empty dict if cancelled / no GUI."""
    try:
        import tkinter as tk
        from tkinter import filedialog, messagebox
    except Exception:
        return {}
    root = tk.Tk(); root.withdraw()
    folder = filedialog.askdirectory(
        title="Select the dataset folder (it will find each strain's "
              "fluorescence_results.csv automatically)",
    )
    found = find_csvs_recursive(folder) if folder else {}
    if folder and not found:
        try:
            messagebox.showwarning(
                "No results found",
                f"No '{RESULTS_SUBDIR}/{RESULTS_CSV}' files were found under:\n"
                f"{folder}\n\nRun the analyser on each strain first.")
        except Exception:
            pass
    root.destroy()
    return found


def main():
    ap = argparse.ArgumentParser(description="Cross-strain comparison plots.")
    ap.add_argument("--parent", default=None,
                    help=f"Folder containing strain subfolders (default: '{DEFAULT_PARENT}').")
    ap.add_argument("--files", nargs="+", default=None,
                    help="Specific results CSV files to compare (skips folder scan). "
                         "Each strain label is taken from the file's strain folder.")
    ap.add_argument("--pick", action="store_true",
                    help="Open a FOLDER dialog: pick the dataset folder and it "
                         "auto-finds every strain's results CSV underneath.")
    ap.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS,
                    help=f"Metrics to plot (default: {' '.join(DEFAULT_METRICS)}). "
                         f"Options: {', '.join(METRIC_LABELS)}")
    args = ap.parse_args()

    # Resolve which CSVs to compare, in priority order:
    #   --files  >  --pick (folder dialog)  >  --parent scan  >  folder dialog
    strain_csvs: dict[str, str] = {}
    out_dir = "."
    if args.files:
        for p in args.files:
            if os.path.isfile(p):
                strain_csvs[_strain_name_for_csv(p)] = p
            else:
                print(f"  ⚠  skipping (not found): {p}")
        out_dir = os.path.dirname(os.path.commonpath(list(strain_csvs.values()))) \
            if strain_csvs else "."
    elif args.pick:
        strain_csvs = pick_folder_gui()
        if strain_csvs:
            out_dir = os.path.dirname(os.path.commonpath(list(strain_csvs.values())))
    else:
        parent = args.parent or DEFAULT_PARENT
        if os.path.isdir(parent):
            strain_csvs = find_csvs_recursive(parent)
            out_dir = parent
        # If nothing found and we're interactive, open the folder picker.
        if not strain_csvs and args.parent is None and sys.stdin.isatty():
            print("No results found by default scan — opening folder picker…")
            strain_csvs = pick_folder_gui()
            if strain_csvs:
                out_dir = os.path.dirname(os.path.commonpath(list(strain_csvs.values())))

    if not strain_csvs:
        raise SystemExit(
            "No results CSVs selected. Use --files <paths>, --pick (file dialog), "
            f"or --parent <folder> containing '<strain>/{RESULTS_SUBDIR}/{RESULTS_CSV}'.")
    print(f"Comparing {len(strain_csvs)} file(s): {', '.join(strain_csvs)}")

    long_df = load_long(strain_csvs, args.metrics)
    if long_df.empty:
        raise SystemExit("No matching metric columns found in the strain CSVs.")

    summary = summarise(long_df)
    summary_path = os.path.join(out_dir, "cross_strain_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"  Tidy summary → {summary_path}")

    out_path = os.path.join(out_dir, "cross_strain_comparison.png")
    plot_grid(long_df, args.metrics, out_path)
    print(f"  Comparison figure → {out_path}")
    if not _HAVE_SCIPY:
        print("  (scipy not available — significance stars omitted.)")


if __name__ == "__main__":
    main()
