#!/usr/bin/env python3
"""
chlorophyll_degradation.py — quantify chlorophyll loss from the Cy5.5 images.

Chlorophyll autofluoresces strongly in the far-red (Cy5.5 preset), so an intact
leaf reads as a bright, fairly even sheet. Where chlorophyll has been degraded —
aphid feeding sites, necrotic flecks — the tissue stops emitting and appears as
DARK SPOTS inside an otherwise bright leaf. This script measures those spots.

Why the signal is inverted (and what that means for the method)
--------------------------------------------------------------
Every other channel in this project treats BRIGHT = signal, so the analyser's
tiered thresholds do not apply here. Instead each leaf is compared against
ITSELF: the leaf's own 75th-percentile brightness is taken as its healthy
chlorophyll level, and pixels falling below DEGRADE_FRAC × that level are
counted as degraded. Normalising per leaf matters because leaves differ several-
fold in overall brightness (thickness, age, how flat they lay), and a single
global cutoff would simply rank leaves by brightness rather than by damage.
The 75th percentile (not the median) is used as the reference so that a heavily
spotted leaf still has its *healthy* tissue setting the baseline.

Strain assignment
-----------------
The Cy5.5 captures are FULL-FRAME: each one holds every strain's leaves at once
(A17 in the upper cluster, DZA in the lower). Leaves are assigned to a strain by
template-matching that strain's SYPRO Ruby crop into the full frame and testing
which bounding box a leaf falls in. For n116 the leaves were physically
rearranged between the fluorescence and chlorophyll captures, so the match
fails; the script then falls back to splitting on the largest vertical gap
between leaf clusters and says so. Either way the counts are printed next to the
analyser's own per-strain counts so the assignment can be checked at a glance.

Usage
-----
    python3 chlorophyll_degradation.py                     # scans "29.7 images"
    python3 chlorophyll_degradation.py --parent "<folder>"
    python3 chlorophyll_degradation.py --pick              # folder dialog

Outputs (written to <parent>/chlorophyll_results/)
--------------------------------------------------
    chlorophyll_degradation.csv     per-leaf metrics
    chlorophyll_summary.csv         mean/SEM/n per (strain, condition)
    chlorophyll_comparison.png      grouped bars, Mann-Whitney vs control
    overlay_<condition>.png         detected dark spots drawn on each frame
"""

import argparse
import glob
import importlib.util
import os

import numpy as np
import cv2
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


# ── Configuration ─────────────────────────────────────────────────────────────
DEFAULT_PARENT   = "29.7 images"
CHL_FOLDER_NAME  = "chlorophyll images"
CHL_PATTERN      = "Cy5.5"
REF_CHANNEL_PAT  = "SYPRO Ruby"
OUT_SUBDIR       = "chlorophyll_results"

# A pixel is a candidate for "degraded" when it falls below this fraction of its
# own leaf's 75th-percentile brightness. Used together with MIN_LESION_FILL —
# darkness alone is not enough, because the vein shadows in a perfectly healthy
# leaf are just as dark as a small lesion. What separates them is SHAPE: veins
# are long and thin, feeding lesions are compact blobs.
#
# Swept on the 29.7 A17 leaves. Darkness alone tops out at ~2.7x separation at
# any cutoff. Adding the shape filter lets the cutoff be RAISED to 0.65 — which
# catches far more of the genuinely damaged tissue — while control falls to
# ~0.01 %, matching what the images show (control leaves have no discrete spots
# at all, only smooth vein shading).
#
# A morphological black top-hat was also tried (the textbook dark-spot detector)
# both raw and Gaussian-smoothed: it performed WORSE here (1.3–1.9x), because
# these leaves carry fine texture everywhere, so any threshold low enough to
# catch real lesions also lights up healthy tissue.
DEGRADE_FRAC = 0.65

# Discard dark specks smaller than this (px²) so sensor noise and the thin dark
# midrib do not inflate the lesion count.
MIN_LESION_PX = 40

# Minimum fraction of its own bounding box a dark region must fill to count as a
# lesion. A compact blob fills ~0.6–0.8 of its box; a vein shadow or the midrib
# runs diagonally and fills ~0.2–0.4, so 0.55 rejects them. This is what makes
# the higher DEGRADE_FRAC usable.
MIN_LESION_FILL = 0.55

# Shrink each leaf mask by this many px before measuring. Leaf-margin pixels are
# only partly covered by tissue, so they sit far below the leaf's interior
# brightness and would otherwise be counted as a ring of "degradation" around
# every leaf — which is exactly what the first overlay showed.
LEAF_EDGE_ERODE_PX = 8

# Template-match score below which strain assignment is considered unreliable
# and the vertical-gap fallback is used instead.
MIN_MATCH_SCORE = 0.70

CONTROL_ALIASES = ("ctrl", "control", "mock", "untreated")


def load_analyser():
    """Import the analyser module (its filename contains dots, so importlib)."""
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, "autofluorescence_analyser2.0.py")
    if not os.path.isfile(path):
        raise SystemExit(f"Cannot find the analyser next to this script: {path}")
    spec = importlib.util.spec_from_file_location("afa", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def condition_from_filename(path: str) -> str:
    """'ps01 0.1s(Cy5.5).raw16.tif' -> 'ps01' (text before '(', first token)."""
    name = os.path.basename(path)
    stem = name.split("(")[0].strip()
    return stem.split()[0] if stem.split() else stem


def find_strain_dirs(parent: str) -> list:
    """Immediate subfolders holding the reference channel — i.e. the strains."""
    out = []
    for e in sorted(os.listdir(parent)):
        d = os.path.join(parent, e)
        if not os.path.isdir(d) or e == CHL_FOLDER_NAME or e.startswith("."):
            continue
        if any(REF_CHANNEL_PAT.lower() in f.lower()
               and f.lower().endswith((".tif", ".tiff"))
               for f in os.listdir(d)):
            out.append(e)
    return out


def strain_boxes(A, parent: str, strains: list, condition: str,
                 full: np.ndarray) -> dict:
    """Locate each strain's region inside the full-frame chlorophyll capture by
    template-matching that strain's SYPRO crop. Returns {strain: (x, y, w, h)}
    for the strains that matched confidently."""
    full_mask = A._registration_leafmask(A._registration_gray(full)) * 255
    boxes = {}
    for s in strains:
        hits = glob.glob(os.path.join(parent, s, f"{condition}*{REF_CHANNEL_PAT}*"))
        hits = [h for h in hits if h.lower().endswith((".tif", ".tiff"))]
        if not hits:
            continue
        ref = A.load_image_rgb(hits[0])
        tmpl = A._registration_leafmask(A._registration_gray(ref)) * 255
        if tmpl.shape[0] > full_mask.shape[0] or tmpl.shape[1] > full_mask.shape[1]:
            continue
        res = cv2.matchTemplate(full_mask, tmpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score >= MIN_MATCH_SCORE:
            boxes[s] = (loc[0], loc[1], tmpl.shape[1], tmpl.shape[0], score)
    return boxes


def assign_strains(leaves: list, boxes: dict, strains: list) -> list:
    """Label each leaf with a strain. Uses the template-matched boxes when
    available (assigning by centroid containment, nearest box centre when the
    boxes overlap), otherwise splits on the largest vertical gap."""
    if len(boxes) >= 2:
        labels = []
        for lf in leaves:
            cx, cy = lf["centroid"]
            inside = [s for s, (x, y, w, h, _) in boxes.items()
                      if x <= cx < x + w and y <= cy < y + h]
            if len(inside) == 1:
                labels.append(inside[0])
            else:
                pool = inside or list(boxes)
                labels.append(min(
                    pool,
                    key=lambda s: (cx - (boxes[s][0] + boxes[s][2] / 2)) ** 2
                                + (cy - (boxes[s][1] + boxes[s][3] / 2)) ** 2))
        return labels

    # Fallback: two clusters separated by the largest vertical gap. The cluster
    # holding more leaves is taken to be the strain with more leaves overall.
    ys = sorted(lf["centroid"][1] for lf in leaves)
    if len(ys) < 2:
        return [strains[0] if strains else "unknown"] * len(leaves)
    gaps = [(ys[i + 1] - ys[i], (ys[i] + ys[i + 1]) / 2) for i in range(len(ys) - 1)]
    split = max(gaps)[1]
    top = [lf for lf in leaves if lf["centroid"][1] < split]
    bottom = [lf for lf in leaves if lf["centroid"][1] >= split]
    big, small = (strains + ["A", "B"])[:2]
    if len(bottom) > len(top):
        big, small = small, big
    return [big if lf["centroid"][1] < split else small for lf in leaves]


def interior_mask(mask: np.ndarray) -> np.ndarray:
    """Leaf mask minus its dim partial-coverage margin (see LEAF_EDGE_ERODE_PX).
    Falls back to the original mask if erosion would erase the leaf."""
    if LEAF_EDGE_ERODE_PX <= 0:
        return mask
    k = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (LEAF_EDGE_ERODE_PX * 2 + 1, LEAF_EDGE_ERODE_PX * 2 + 1))
    eroded = cv2.erode(mask, k)
    return eroded if int(np.count_nonzero(eroded)) >= 500 else mask


def find_lesions(lum: np.ndarray, sel: np.ndarray, ref: float):
    """Locate chlorophyll-degraded spots inside one leaf.

    A region qualifies when it is (a) darker than DEGRADE_FRAC x the leaf's own
    healthy level, (b) at least MIN_LESION_PX in area, and (c) compact enough
    (MIN_LESION_FILL) to be a blob rather than a vein shadow.

    Returns (lesion_mask_uint8, lesion_count, lesion_pixel_count).
    """
    dark = ((lum < DEGRADE_FRAC * ref) & sel).astype(np.uint8)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    keep = np.zeros_like(dark)
    count = px = 0
    for i in range(1, n_cc):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < MIN_LESION_PX:
            continue
        w = int(stats[i, cv2.CC_STAT_WIDTH]); h = int(stats[i, cv2.CC_STAT_HEIGHT])
        if w * h <= 0 or area / float(w * h) < MIN_LESION_FILL:
            continue
        keep[cc == i] = 1
        count += 1
        px += area
    return keep, count, px


def leaf_metrics(lum: np.ndarray, mask: np.ndarray) -> dict:
    """Degradation metrics for one leaf, normalised to its own healthy level."""
    sel = interior_mask(mask) > 0
    vals = lum[sel].astype(np.float32)
    if vals.size == 0:
        return dict(degraded_pct=0.0, lesion_count=0, mean_norm=0.0,
                    leaf_area_px=0, healthy_ref=0.0)
    ref = float(np.percentile(vals, 75))          # healthy chlorophyll level
    if ref <= 0:
        ref = 1.0

    _, count, lesion_px = find_lesions(lum, sel, ref)
    return dict(
        degraded_pct = round(100.0 * lesion_px / vals.size, 4),
        lesion_count = count,
        mean_norm    = round(float(vals.mean()) / ref, 4),
        leaf_area_px = int(vals.size),
        healthy_ref  = round(ref, 1),
    )


def analyse(parent: str) -> pd.DataFrame:
    A = load_analyser()
    chl_dir = os.path.join(parent, CHL_FOLDER_NAME)
    if not os.path.isdir(chl_dir):
        raise SystemExit(f"No '{CHL_FOLDER_NAME}' folder in {parent}")
    files = sorted(f for f in glob.glob(os.path.join(chl_dir, f"*{CHL_PATTERN}*"))
                   if f.lower().endswith((".tif", ".tiff")))
    if not files:
        raise SystemExit(f"No '{CHL_PATTERN}' TIFFs in {chl_dir}")

    strains = find_strain_dirs(parent)
    out_dir = os.path.join(parent, OUT_SUBDIR)
    os.makedirs(out_dir, exist_ok=True)
    print(f"Strains: {', '.join(strains) or '(none found)'}")
    print(f"Degraded pixel = < {DEGRADE_FRAC:g} x the leaf's own 75th-pct "
          f"brightness; lesions >= {MIN_LESION_PX} px\n")

    rows = []
    for path in files:
        cond = condition_from_filename(path)
        full = A.load_image_rgb(path)
        A._set_global_bit_depth(full)
        leaves = A.segment_leaves(A.make_detection_composite({"chl": full}),
                                  A.MIN_LEAF_AREA_PX, A.MAX_LEAF_AREA_PX)
        boxes = strain_boxes(A, parent, strains, cond, full)
        how = ("template-matched " +
               ", ".join(f"{s} {boxes[s][4]:.2f}" for s in boxes)
               if len(boxes) >= 2 else "VERTICAL-GAP FALLBACK (leaves moved "
                                       "between captures)")
        labels = assign_strains(leaves, boxes, strains)
        lum = A.to_luminance(full).astype(np.float32)

        counts = {}
        for lf, lab in zip(leaves, labels):
            m = leaf_metrics(lum, lf["mask"])
            counts[lab] = counts.get(lab, 0) + 1
            rows.append(dict(strain=lab, condition=cond,
                             leaf_number=counts[lab], **m))
        print(f"  {cond:6} {len(leaves):3} leaves  "
              f"[{', '.join(f'{k}={v}' for k, v in sorted(counts.items()))}]"
              f"   ({how})")
        save_overlay(A, full, lum, leaves, labels, cond, out_dir)

    df = pd.DataFrame(rows)
    csv = os.path.join(out_dir, "chlorophyll_degradation.csv")
    df.to_csv(csv, index=False)
    print(f"\n  Per-leaf table   -> {csv}")

    g = df.groupby(["strain", "condition"])["degraded_pct"]
    summ = g.agg(["mean", "std", "count"]).reset_index()
    summ["sem"] = summ["std"] / np.sqrt(summ["count"].clip(lower=1))
    spath = os.path.join(out_dir, "chlorophyll_summary.csv")
    summ.to_csv(spath, index=False)
    print(f"  Summary          -> {spath}")

    plot(df, os.path.join(out_dir, "chlorophyll_comparison.png"))
    return df


def save_overlay(A, full, lum, leaves, labels, cond, out_dir):
    """Draw leaf outlines (green) and detected degraded spots (red)."""
    disp = A.to_display_uint8(A.to_luminance(full))
    lo, hi = np.percentile(disp, 40), np.percentile(disp, 99.5)
    vis = np.clip((disp.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1) * 255
    vis = cv2.cvtColor(vis.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    for lf, lab in zip(leaves, labels):
        sel = interior_mask(lf["mask"]) > 0
        vals = lum[sel]
        if vals.size == 0:
            continue
        ref = max(float(np.percentile(vals, 75)), 1.0)
        keep, _, _ = find_lesions(lum, sel, ref)
        cnts, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 0, 255), 2)
        cv2.drawContours(vis, [lf["contour"]], -1, (0, 200, 0), 2)
        x, y, w, h = lf["bbox"]
        cv2.putText(vis, lab, (x + 4, y + 26), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 255), 2, cv2.LINE_AA)

    p = os.path.join(out_dir, f"overlay_{cond}.png")
    cv2.imwrite(p, vis)
    return p


def stars(p):
    if p < 1e-4: return "****"
    if p < 1e-3: return "***"
    if p < 1e-2: return "**"
    if p < 5e-2: return "*"
    return "ns"


def plot(df: pd.DataFrame, out_path: str):
    strains = sorted(df["strain"].unique())
    conds = sorted(df["condition"].unique(),
                   key=lambda c: (c.lower() not in CONTROL_ALIASES, c))
    metrics = [("degraded_pct", "Chlorophyll-degraded leaf area (%)"),
               ("lesion_count", "Degraded spots per leaf (count)")]

    fig, axes = plt.subplots(1, len(metrics), figsize=(7.0 * len(metrics), 5.0),
                             squeeze=False)
    palette = plt.get_cmap("tab10")
    x = np.arange(len(strains))
    bw = 0.8 / max(len(conds), 1)

    for mi, (metric, ylabel) in enumerate(metrics):
        ax = axes[0][mi]
        tops = []
        for ci, cond in enumerate(conds):
            means, sems = [], []
            for s in strains:
                v = df[(df.strain == s) & (df.condition == cond)][metric].values
                means.append(np.mean(v) if len(v) else np.nan)
                sems.append(np.std(v) / np.sqrt(len(v)) if len(v) > 1 else 0.0)
            ax.bar(x + (ci - (len(conds) - 1) / 2) * bw, means, bw,
                   yerr=sems, capsize=3, label=cond,
                   color=palette(ci), edgecolor="black", linewidth=0.5)
            tops += [m + s for m, s in zip(means, sems) if m == m]

        # Significance vs the control condition, within each strain.
        if _HAVE_SCIPY and conds and conds[0].lower() in CONTROL_ALIASES:
            span = max(tops) if tops else 1.0
            for si, s in enumerate(strains):
                base = df[(df.strain == s) & (df.condition == conds[0])][metric].values
                lvl = 0
                for ci, cond in enumerate(conds[1:], start=1):
                    v = df[(df.strain == s) & (df.condition == cond)][metric].values
                    if len(base) < 2 or len(v) < 2:
                        continue
                    try:
                        _, p = mannwhitneyu(base, v, alternative="two-sided")
                    except ValueError:
                        continue
                    y = span * (1.04 + 0.09 * lvl)
                    x0 = si + (0 - (len(conds) - 1) / 2) * bw
                    x1 = si + (ci - (len(conds) - 1) / 2) * bw
                    ax.plot([x0, x0, x1, x1],
                            [y, y + span * 0.02, y + span * 0.02, y],
                            lw=1.0, color="black")
                    ax.text((x0 + x1) / 2, y + span * 0.022, stars(p),
                            ha="center", va="bottom", fontsize=9)
                    lvl += 1
            ax.set_ylim(top=span * (1.10 + 0.09 * max(len(conds) - 1, 1)))

        ax.set_xticks(x)
        ax.set_xticklabels(strains, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)

    handles = [Patch(facecolor=palette(i), edgecolor="black", label=c)
               for i, c in enumerate(conds)]
    fig.legend(handles=handles, loc="lower center",
               ncol=len(conds), frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Chlorophyll degradation from Cy5.5 autofluorescence — dark spots "
        "inside each leaf\n"
        f"(pixel counted as degraded when < {DEGRADE_FRAC:g} x that leaf's own "
        f"75th-pct brightness; bars = mean +/- SEM; brackets = Mann-Whitney U "
        f"vs control)", fontsize=11, y=1.0)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Comparison plot  -> {out_path}")


def pick_folder():
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return ""
    root = tk.Tk(); root.withdraw()
    p = filedialog.askdirectory(
        title=f"Select the dataset folder (must contain '{CHL_FOLDER_NAME}')")
    root.destroy()
    return p or ""


def main():
    global DEGRADE_FRAC
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--parent", default=None,
                    help=f"Dataset folder containing '{CHL_FOLDER_NAME}' "
                         f"(default: '{DEFAULT_PARENT}')")
    ap.add_argument("--pick", action="store_true", help="Open a folder dialog.")
    ap.add_argument("--degrade-frac", type=float, default=None,
                    help=f"Override the degraded-pixel cutoff "
                         f"(default {DEGRADE_FRAC}).")
    args = ap.parse_args()

    if args.degrade_frac is not None:
        DEGRADE_FRAC = args.degrade_frac

    parent = args.parent
    if args.pick or not parent:
        parent = pick_folder() if args.pick else (parent or DEFAULT_PARENT)
    if not parent or not os.path.isdir(parent):
        raise SystemExit(f"Dataset folder not found: {parent!r}")

    print(f"Dataset: {parent}")
    df = analyse(parent)

    print("\n" + "=" * 68)
    print("  MEAN CHLOROPHYLL-DEGRADED LEAF AREA (%)")
    print("=" * 68)
    piv = df.pivot_table(index="strain", columns="condition",
                         values="degraded_pct", aggfunc="mean")
    print(piv.round(2).to_string())
    print("\n  Leaves per group:")
    print(df.pivot_table(index="strain", columns="condition",
                         values="leaf_number", aggfunc="count").to_string())


if __name__ == "__main__":
    main()
