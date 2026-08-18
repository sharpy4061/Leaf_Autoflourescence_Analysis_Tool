"""
Leaf Fluorescence Analysis Script
==================================
Segments individual leaves from fluorescence microscopy images,
assigns them to experimental conditions by row position, and
calculates per-channel fluorescence coverage and intensity metrics.

OUTPUTS (saved to OUTPUT_DIR):
  - fluorescence_results.csv     : One row per leaf, all metrics
  - condition_summary.csv        : Mean ± SD per condition per channel
  - leaf_segmentation.png        : QC image showing detected leaf outlines
  - fluorescence_plots.png       : Bar + scatter plots per channel/condition

USAGE:
  1. Edit the USER CONFIGURATION block below.
  2. Run:  python leaf_fluorescence_analysis.py

REQUIREMENTS:
  pip install opencv-python numpy pandas matplotlib scipy
"""

import cv2
import numpy as np
import pandas as pd
import os
import sys
import math
import argparse
import subprocess
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches
import matplotlib.ticker
from typing import Optional
from itertools import combinations
from scipy import stats as scistats

# =============================================================================
# USER CONFIGURATION — edit this block before running
# =============================================================================

# Base directory containing condition folders
BASE_DIR = "7:5 A17"

# Condition folder names and their display names
CONDITION_FOLDERS = {
    "control": "Control",
    "PS01":    "PS01_aphid",
    "n116":    "N116_aphid",
}

# Channel names and their JPEG filename patterns (will be found in each condition folder)
CHANNEL_PATTERNS = {
    "DyLight 488":   "DyLight 488",
    "SYPRO Ruby":    "SYPRO Ruby",
    "IRDye 800CW":   "IRDye 800CW",
}

# Per-channel independent analysis. When True, leaves are detected and measured
# SEPARATELY in each channel's own image. NOTE: dim channels (e.g. DyLight 488
# in healthy control tissue) cannot self-segment their leaves, so this mode is
# usually inferior to REGISTER_CHANNELS below. Kept for reference/datasets where
# every channel is bright. Default False.
PER_CHANNEL_ANALYSIS = False
# Channel whose detected leaves define the official count/numbering (per-channel
# mode), and the registration target frame (registration mode).
PER_CHANNEL_REFERENCE = "SYPRO Ruby"

# ── Channel registration ──────────────────────────────────────────────────────
# The Bio-Rad ChemiDoc exports each channel cropped to a different window of the
# sensor, so the raw channel TIFFs do NOT pixel-overlay (the same leaf lands in
# a different place in each channel). When True, every channel is registered to
# the PER_CHANNEL_REFERENCE frame (scale + translation, found by leaf-mask
# cross-correlation) BEFORE building the detection composite, so one leaf mask
# set lines up with every channel — fixing boundaries on every channel while
# keeping dim channels measurable (the bright reference defines the leaves).
REGISTER_CHANNELS = True
# Registration scale search range (the offset is usually pure translation,
# scale ≈ 1.0, but one ChemiDoc capture can differ in magnification).
REGISTER_SCALE_MIN = 0.70
REGISTER_SCALE_MAX = 1.45
REGISTER_SCALE_STEP = 0.03
# Below this normalised-cross-correlation peak, a channel's registration is
# considered UNRELIABLE and is flagged in the console + parameters sheet so the
# affected image can be checked / handled manually.
REGISTER_MIN_NCC = 0.60
# Percentile stretch used to build the 8-bit image the registration leaf-mask is
# thresholded from. A plain 16→8-bit downcast plus min-max normalisation lets a
# handful of saturated infested foci (DyLight/IRDye reach 65535 where the leaf
# body sits at only ~2–7k) squash the whole leaf body into 2–3 grey levels, so
# the mask captures the foci instead of the leaves and the confidence collapses
# (ncc 0.26–0.30 on the 29.7 infested trays, despite the alignment being right).
# Clipping at the 98th percentile makes the leaf body — not the foci — set the
# white point, which restores ncc ≥ 0.94 across every image tested.
REGISTER_GRAY_PCT_LO = 40.0
REGISTER_GRAY_PCT_HI = 98.0

# ── Per-leaf registration QC (drop leaves that moved between exposures) ────────
# Even when a channel registers well overall, an INDIVIDUAL leaf can be in the
# wrong place — e.g. the tray was nudged when sliding it into the imager, so a
# few leaves shifted between the reference exposure and this channel's exposure.
# For every leaf × channel we locate the channel's actual leaf blob near the
# reference mask and measure how far its centroid sits from the mask. If that
# offset exceeds MISREG_MAX_OFFSET_FRAC of the leaf width, the leaf is treated
# as MIS-REGISTERED in that channel and (when AUTO_EXCLUDE_MISREGISTERED) its
# measurement for that channel is dropped (left blank in the CSV) and drawn in
# red on the overlay. Channels too dim to show a blob are left untouched.
AUTO_EXCLUDE_MISREGISTERED = False
MISREG_MAX_OFFSET_FRAC = 0.30      # centroid offset (× leaf width) to flag
MISREG_MIN_SIGNAL_AREA_FRAC = 0.30 # blob must be ≥ this × leaf area to assess


# Per-leaf local mask refinement. After the global per-channel registration,
# each leaf's mask is fine-aligned INDIVIDUALLY onto that channel's actual leaf
# (a small cross-correlation search), so the mask snaps precisely onto the leaf
# even if the global transform left a few px of residual offset OR an individual
# leaf shifted a little when the tray was loaded. A leaf whose best match is at
# the very edge of the search window (it moved too far, or isn't present in that
# channel) is flagged as mis-registered instead of snapped. Where alignment is
# already good the shift is ~0px, so well-registered strains are unaffected.
REFINE_LEAF_REGISTRATION = True
REFINE_SEARCH_PX = 40              # ± local search radius (px) for the snap

# Master switch for AUTOMATIC disqualification of leaves/channels that look
# mis-registered. When False (default), the analyser never drops a leaf or a
# channel on its own — it keeps the local snap (which only ever nudges a mask a
# few px onto its leaf and is safe) but does NOT:
#   • exclude a "poorly-registered" channel from the detection composite,
#   • detect-and-rematch leaves in a poorly-registered channel (this could
#     invent leaves / drop correct ones — the DZA DyLight problem),
#   • flag/blank any leaf×channel measurement.
# Removing a leaf is then entirely MANUAL via MANUAL_EXCLUDE_LEAVES /
# --exclude-leaves, which is more reliable than the automatic heuristics.
# Set True to restore the automatic behaviour.
AUTO_DISQUALIFY_MISREGISTERED = False

# Manual leaf exclusion. Force-drop specific leaves entirely (all channels) —
# use after eyeballing the overlays for leaves you don't trust. Leaf numbers
# are the L1, L2… labels in the overlays. Two forms are accepted:
#
#   • STRAIN-AWARE (recommended when one config file covers several strains —
#     each strain is still a separate run, but only its own leaves are dropped):
#       MANUAL_EXCLUDE_LEAVES = {
#           "SNIL": {"infested": [6]},
#           "A17":  {"control": [3], "infested": [7, 8]},
#       }
#
#   • STRAIN-BLIND (top-level keys are condition names → applies to EVERY strain
#     you run, so only use this if the same leaf number is bad in all strains):
#       MANUAL_EXCLUDE_LEAVES = {"infested": [6], "control": [3]}
#
# The per-run flag --exclude-leaves "infested:6, control:3" is always scoped to
# the single strain named by --base-dir, so it never needs a strain key.
MANUAL_EXCLUDE_LEAVES: dict = {"SNIL": "infested:6"}


def _manual_exclusions_for(strain_ids, condition: str) -> list[int]:
    """Resolve MANUAL_EXCLUDE_LEAVES for a given strain + condition, supporting
    both the strain-aware ({strain: {condition: [...]}}) and strain-blind
    ({condition: [...]}) layouts.

    ``strain_ids`` is one or more identifiers for the current strain (the
    auto-detected short name like "RNIL" AND the dataset folder name like
    "RNIL-174"); a config key matches if it case-insensitively equals either, or
    is a substring of one (so "RNIL" matches the "RNIL-174" folder and vice
    versa)."""
    if not MANUAL_EXCLUDE_LEAVES:
        return []
    if isinstance(strain_ids, str):
        strain_ids = [strain_ids]
    ids = [s.lower() for s in strain_ids if s]
    # Strain-aware: a top-level key whose value is a dict of {condition: [...]}.
    for key, val in MANUAL_EXCLUDE_LEAVES.items():
        if isinstance(val, dict):
            k = key.lower()
            if any(k == i or k in i or i in k for i in ids):
                return list(val.get(condition, []))
    # Strain-blind: top-level keys are conditions.
    val = MANUAL_EXCLUDE_LEAVES.get(condition)
    if isinstance(val, (list, tuple)):
        return list(val)
    return []

# ── Thresholding ──────────────────────────────────────────────────────────────
#
# Two modes are supported:
#
#   1. FIXED THRESHOLDS  (USE_FIXED_THRESHOLDS = True)
#      Per-channel low/mid/high cutoffs are read directly from
#      FIXED_CHANNEL_THRESHOLDS below. The Control condition is NOT
#      consulted for threshold derivation. This is the right choice when:
#        • Control leaves are overexposed in one or more channels
#          (uniform near-white instead of dim-with-occasional-spots),
#          which renders the percentile method blind to moderate-intensity
#          treatment signal.
#        • You need bit-identical, dataset-independent cutoffs across
#          multiple experimental runs for direct comparison.
#        • Your assay has well-characterised "signal" intensity ranges
#          per fluorophore that don't depend on the per-experiment Control.
#
#   2. CONTROL-DERIVED  (USE_FIXED_THRESHOLDS = False)
#      Thresholds are derived at runtime from percentiles of the Control
#      pixel pool (see CONTROL_PERCENTILES). Best when the Control
#      genuinely represents healthy-baseline tissue and is well-exposed
#      in every channel.
#
# Default is FIXED, because percentile-derived cutoffs from overexposed
# Controls are the most common failure mode in this pipeline.
USE_FIXED_THRESHOLDS = True

# Per-channel (low, mid, high) intensity thresholds in 8-bit grey values
# (0–255). These are used when USE_FIXED_THRESHOLDS = True. Channel names
# must match the keys in CHANNEL_PATTERNS.
#
# Rationale for the defaults (background-subtracted images, 0–255 scale):
#   • low  ≈ ×8 above background noise — catches any real fluorescence
#            signal above leaf autofluorescence floor
#   • mid  ≈ moderate signal foci (visible "spots" in overlays)
#   • high ≈ bright spots (saturated or near-saturated foci)
#
# These values were calibrated against the metabolomics dataset where
# treatment leaves have dark bodies (~30–80) with discrete bright spots
# reaching 200+. Adjust per assay if your imaging gain/dyes differ.
#
# Bit-depth scaling: values here are always specified in 8-bit (0–255).
# If the loaded images are 16-bit TIFFs (Bio-Rad ChemiDoc native), the
# script auto-scales these thresholds by ×257 at runtime so the same
# fractional cutoff applies regardless of bit depth.  No need to edit
# this dict when moving between JPEG and TIFF datasets.
#
# 2026-05-26 recalibration against the 26.5 calibration TIFFs.  Pixel-
# distribution analysis showed the previous (50, 120, 200) for DyLight 488
# sat *above* the infested-leaf p95 (=32 in 8-bit), so essentially no
# real signal was being detected.  New values target ~control p95 for the
# low threshold so any pixel brighter than the brightest healthy tissue
# counts as biological signal:
#
#   DyLight 488   control p95 ≈ 11,  infested p95 ≈ 32   → low 15, mid 35, high 80
#   SYPRO Ruby    control p95 ≈ 36,  infested p95 ≈ 77   → low 40, mid 80, high 140
#   IRDye 800CW   control p95 ≈ 25,  infested p95 ≈ 48   → low 30, mid 50, high 90
#
# 2026-06-10 IRDye 800CW recalibration for the LONGER-EXPOSURE re-shoot.
# The IRDye channel was re-imaged at a longer exposure (the full-frame "img4"
# captures) — ~4× brighter and, critically, at native scale so it now registers
# cleanly to SYPRO (ncc 0.96–0.97 across all strains, vs the old mis-cropped
# 0.56). Re-measuring the new background-subtracted, leaf-masked signal:
#   IRDye 800CW   control p95 ≈ 81–102, infested A17 p95 ≈ 197 → low 110, mid 150, high 200
# At low=110 every strain's control stays clean (≤1.3 % coverage) while A17
# infested marks ~26 % of leaf area; DZA/RNIL infested show their weak real
# response and SNIL infested correctly stays ~0 (lower IRDye than its control).
# NOTE: these IRDye cutoffs are tied to the img4 exposure — re-derive them if
# the IRDye exposure changes again. (DyLight/SYPRO were not re-shot.)
FIXED_CHANNEL_THRESHOLDS = {
    "DyLight 488":   (15, 35,  80),
    "SYPRO Ruby":    (40, 80, 140),
    "IRDye 800CW":   (110, 150, 200),
}

# Fixed top-to-bottom (and print) order for channels so every figure and the
# console comparison list channels consistently: DyLight 488, then SYPRO Ruby,
# then IRDye 800CW. Channels not in this list keep their discovery order, after
# the known ones.
CHANNEL_DISPLAY_ORDER = ["DyLight 488", "SYPRO Ruby", "IRDye 800CW"]


def order_channels(channels) -> list:
    """Return `channels` sorted into CHANNEL_DISPLAY_ORDER, with any unknown
    channel names kept (in their original order) after the known ones."""
    known = [c for c in CHANNEL_DISPLAY_ORDER if c in channels]
    extra = [c for c in channels if c not in CHANNEL_DISPLAY_ORDER]
    return known + extra

# ── Control-derived thresholding (used only when USE_FIXED_THRESHOLDS = False)
# Per-channel intensity-tier thresholds are DERIVED AT RUNTIME from the
# distribution of in-leaf pixel intensities in the Control condition, channel
# by channel. The three tiers are percentiles of the Control pixel pool:
#
#   low  → CONTROL_PERCENTILES[0] (default 95th)   — unusual in healthy tissue
#   mid  → CONTROL_PERCENTILES[1] (default 99th)   — rare in healthy tissue
#   high → CONTROL_PERCENTILES[2] (default 99.9th) — very rare in healthy tissue
#
# Rationale: pixels brighter than the 95th percentile of Control occur in
# ≤5% of unstressed leaf tissue, so they represent statistically meaningful
# departures from biological baseline. Anchoring cutoffs to the Control
# distribution makes them defensible against arbitrary-threshold criticism.
CONTROL_PERCENTILES = (95.0, 99.0, 99.9)

# Which condition's leaves to use as the control reference for threshold
# derivation. Must match a display name in CONDITION_FOLDERS.
CONTROL_CONDITION_NAME = "Control"

# Fallback thresholds — used only if Control leaves can't be sampled
# (e.g. Control condition missing or yielded zero leaves).
FALLBACK_FLUOR_THRESHOLDS = (30, 90, 180)

# Additional erosion (px) applied to Control leaf masks ONLY for the purpose
# of threshold derivation. This pulls the threshold-sampling region inward
# from the leaf boundary, excluding the bright trichome / edge-halo zones
# that are common in some plant lines (e.g. Capucine). Without this, the
# Control percentiles get inflated by saturated edge pixels and the derived
# cutoffs end up near 255 — making the tier metrics useless. The analysis
# masks themselves are unaffected; only threshold derivation uses this
# tighter region.
THRESHOLD_INTERIOR_ERODE_PX = 25

# Automatic outlier rejection on Control leaves used for threshold derivation.
# Each Control leaf's mean luminance (averaged across all channels) is computed,
# and any leaf whose modified-z-score (|x − median| / (1.4826 · MAD)) exceeds
# this threshold is dropped before pooling pixels for percentile computation.
# Typical use: a Control leaf with a damaged surface or unusually dense
# trichome edge that would otherwise inflate the thresholds.
# Set to 0 to disable auto-rejection. Manually overridden by --control-leaves
# on the command line, in which case auto-rejection is skipped entirely.
CONTROL_LEAF_OUTLIER_MAD = 2.5

# Pixels at or above this luminance are excluded from the Control pixel pool
# before computing percentiles. Saturated pixels carry no usable intensity
# information (the sensor has clipped) and would otherwise drag the high-tier
# threshold to 255. Setting to 255 disables the filter.
#
# ── Overexposed controls ──────────────────────────────────────────────────────
# If control leaves are overexposed in a channel (e.g. uniformly near-white
# on the imager), the 95th-percentile threshold ends up at 200–240+ — so
# high that treatment-leaf signal at 100–200 is completely missed. In that
# situation, LOWER this value to exclude the overexposed pixels from the
# percentile calculation. For example, setting it to 180 means "any control
# pixel ≥180 is considered saturated / uninformative; only pixels 0–179 are
# used to compute the percentile cutoffs." This causes the derived thresholds
# to reflect the non-saturated portion of the control distribution and can
# drop the low cutoff from an unusable 230 to a biologically meaningful 100.
#
# Rule of thumb:
#   • If the control images appear uniformly grey/white in a channel →
#     lower this to 150–180 and re-run.
#   • For well-exposed controls where only occasional pixels clip → keep
#     at 250 (current default) or 220–240.
THRESHOLD_SATURATION_CLIP = 250

# Hard ceiling on the derived per-channel thresholds. When control leaves are
# overexposed even after lowering THRESHOLD_SATURATION_CLIP, this gives a
# last-resort cap so the analysis never becomes completely blind.
#
#   THRESHOLD_LOW_MAX   — maximum allowed low-tier threshold (default: 235)
#   THRESHOLD_MID_MAX   — maximum allowed mid-tier threshold (default: 248)
#   THRESHOLD_HIGH_MAX  — maximum allowed high-tier threshold (default: 253)
#
# Set any of these to 255 to disable capping for that tier.
# When a cap is applied a warning is printed and the clamping is recorded in
# the parameters sheet.  A cap in the low tier is the most impactful: it
# ensures that at least some treatment-leaf pixels (those above the cap) are
# counted as signal even if the control distribution is pathologically high.
THRESHOLD_LOW_MAX  = 235
THRESHOLD_MID_MAX  = 248
THRESHOLD_HIGH_MAX = 253

# Per-image background subtraction. For each (condition, channel) image, the
# median luminance of non-leaf pixels is taken as the sensor/dark-noise floor
# and subtracted from the whole image before threshold derivation and metric
# computation. Standard practice in fluorescence imaging — corrects for the
# elevated noise floor that comes from high-gain acquisitions and makes
# thresholds reflect signal above noise rather than signal plus noise.
#
# Set to False to disable (run analysis on raw images, as before).
APPLY_BACKGROUND_SUBTRACTION = True

# Minimum connected-component size (px) for an above-threshold cluster to
# count as real signal. Pixels that pass the threshold but are part of a
# blob smaller than this are discarded as noise speckles. Genuine biological
# signal (organelles, deposits, feeding sites) spans multiple adjacent pixels
# whereas sensor read-noise and dust specks are usually 1–3-pixel events.
#
# Applied independently to each tier mask (low/mid/high) so e.g. a 4-pixel
# cluster of mid-bright pixels can survive in the low tier but be rejected
# in the mid tier. Set to 1 to disable (count every above-threshold pixel).
MIN_SIGNAL_CLUSTER_PX = 5

# Threshold-relative intensity mode. When True, the intensity-aggregating
# metrics (mean_fluor_intensity, integrated_density, weighted_coverage) are
# computed using each pixel's EXCESS over the low threshold rather than its
# absolute grey value. So a pixel at intensity 25 with threshold 21
# contributes 4 (the excess) instead of 25 (the absolute intensity).
#
# Rationale: the percentile method puts ~5% of Control pixels just above the
# low threshold by construction. With absolute intensities, each contributes
# its full grey value to the sum, leaving Control with a small but persistent
# "weighted_coverage" baseline. Threshold-relative makes Control near-zero
# (correct — Control by definition has no signal above noise) while leaving
# treatment magnitudes essentially unchanged, sharpening the contrast.
#
# Set to False to revert to absolute-intensity formulas.
USE_THRESHOLD_RELATIVE_INTENSITY = True

# ── Significance display ──────────────────────────────────────────────────────
# When a dataset has this many conditions or more, drop the `ns`
# (non-significant) brackets from the plots so only the meaningful post-hoc
# comparisons remain. With many conditions there are N·(N−1)/2 pairwise tests
# per metric (21 at N=7, 45 at N=10) and the bracket stack swamps the bars
# otherwise. Set very high (e.g. 999) to always show ns; set very low (e.g. 0)
# to always hide ns regardless of condition count.
SIGNIFICANCE_HIDE_NS_THRESHOLD = 5

# ── Leaf detection ────────────────────────────────────────────────────────────
# Adjust if leaves are being missed or debris is being picked up.
# Real Medicago leaves are typically 15,000–40,000 px²; debris fragments and
# bright-edge halo blobs are ~1–5k px². The floor sits safely above debris while
# keeping genuinely small leaves (the 26.5 A17 control has a small leaf at
# ~7.9k px, and the 29.7 A17 ps01 tray has a real one at ~6.8k — a 7,000 floor
# silently dropped it); the relative-area filter (LEAF_RELATIVE_MIN_AREA_FRACTION)
# gives a second line of defence against fragments in multi-leaf images.
MIN_LEAF_AREA_PX  = 6_000    # Absolute floor — debris is always below this.
MAX_LEAF_AREA_PX  = 600_000  # Absolute ceiling — rejects huge merged blobs.

# Closing kernel diameter (px) used to fill intra-leaf gaps (veins, dim patches)
# after the pre-opening. Applied via _close_without_merging, so raising it fills
# larger internal gaps without risking two nearby leaves being fused.
LEAF_CLOSE_KERNEL_PX = 15

# Relative-size outlier filter applied after the absolute area filter. Any
# leaf candidate smaller than this fraction of the median leaf size in its
# condition is rejected as a likely fragment or partial leaf. Adapts to
# dataset-specific leaf sizes — small leaves in a small-leaf dataset survive,
# but a fragment in a large-leaf dataset is caught.
#
# 0.5 is too aggressive for datasets where naturally-smaller leaves coexist
# with medium ones (e.g. metabolomics images where dim treatment leaves are
# both smaller and dimmer than controls). 0.3 keeps the fragment filter
# meaningful while letting genuine small leaves through.
# Set to 0 to disable entirely.
LEAF_RELATIVE_MIN_AREA_FRACTION = 0.3

# Pre-opening kernel diameter (px) applied to the binary leaf mask BEFORE
# closing. Its job is to break thin connections — petioles attaching leaves
# to support sticks, or leaf-to-leaf bridges. Bigger kernel → more confident
# separation but also fragments dim or narrow leaves.
#
# 25 was the legacy default for the capucine dataset (large dense leaves);
# 19 keeps petiole-breaking effective while preserving dim treatment leaves
# whose binary masks have minor internal gaps (the metabolomics PS01/N116
# leaves where the body is dark and signal is in discrete bright spots).
LEAF_PRE_OPEN_KERNEL_PX = 19

# Distance-transform watershed: try to split each detected leaf blob into
# multiple leaves if it actually contains multiple touching leaves. This is
# the standard image-processing technique for separating objects that touch
# at narrow waists (e.g. two leaves whose trichome haloes overlap). It runs
# AFTER the morphology-based segmentation, on every detected blob — if the
# distance transform has only one "centre" the original mask is kept; if it
# has two or more clearly separated centres, the mask is split at the
# watershed boundary between them.
#
# Set to False to disable.
SPLIT_TOUCHING_LEAVES = True

# Fraction of a blob's maximum distance-to-boundary that a pixel must exceed
# to count as a "leaf centre" candidate for watershed seeding. Lower values
# detect more (and narrower) leaf centres and so split more aggressively;
# higher values are conservative and only split obvious dumbbell shapes.
LEAF_SPLIT_DIST_FRACTION = 0.45

# ── Intensity-core-seeded split (fallback for the distance-transform method) ──
# The distance-transform watershed above seeds from the geometric centres of a
# blob. It fails when two touching leaves have very UNEQUAL brightness (the dim
# leaf never forms a deep-enough distance peak relative to the bright one) or
# when a dim "shadow"/scatter region bridges them — exactly the 26.5 SNIL
# infested case, where a bright leaf and a greyer leaf were joined through a
# flat ~15-grey shadow and segmented as a single "heart". For such blobs we
# instead seed the watershed from bright TISSUE CORES (luminance well above the
# shadow level), which reliably finds one marker per real leaf regardless of
# their relative brightness.
#
# This fallback only runs on CONCAVE blobs (solidity below the gate) that the
# distance method left un-split, so convex single leaves are never touched.
SPLIT_BY_INTENSITY_CORE = True
# Luminance (0–255 composite scale) above which tissue is a confident leaf
# "core" for seeding a split. Must sit above the dim shadow/scatter (~15 on the
# 26.5 TIFFs) and below real leaf-body luminance. 30 cleanly separates the two.
LEAF_SPLIT_CORE_THRESHOLD = 30
# Minimum area (px) of a bright core for it to count as a distinct leaf centre.
# Rejects small bright specks (dust, bright veins) that would over-seed.
LEAF_SPLIT_CORE_MIN_AREA = 250
# Only attempt the core-seeded split on blobs at or below this solidity. A
# convex single leaf (solidity ≈ 0.95+) is never split; a merged pair shows a
# concave waist that drops solidity well below this.
LEAF_SPLIT_MAX_SOLIDITY = 0.90
# When a blob splits into multiple leaves, each resulting leaf is re-grown from
# its bright core through tissue brighter than this level, dropping the dim
# connecting shadow (~15) that bridged the leaves. Set above the shadow level
# and below dim-but-real leaf tissue. 0 disables shadow trimming.
LEAF_SHADOW_TRIM_THRESHOLD = 18

MAX_LEAVES_PER_CONDITION = None  # No cap — keep all detected leaves

# Diameter (px) of the morphological-opening kernel applied to each detected
# leaf mask as a final cleanup. Any protrusion narrower than this is stripped
# away. Raise if petioles are still being included; lower if leaves themselves
# get eroded. Note petioles often have a WIDER base (where they join the leaf
# blade) than their thin tip, so the kernel must exceed the base width — 31
# handles bases up to ~30 px, which fits typical Capucine / A17 imagery.
LEAF_PETIOLE_TRIM_PX = 51

# Solidity = (leaf area) / (convex hull area). Leaves are mostly convex, so a
# clean leaf body has solidity ≥ ~0.92. A leaf with a still-attached petiole
# tail, or a piece of debris stuck on, has lower solidity. When the value
# falls below LEAF_MIN_SOLIDITY a second-pass cleanup is applied: distance-
# transform-based "core re-grow" that keeps only the regions of the mask whose
# interior is at least LEAF_PETIOLE_TRIM_PX/2 deep, then dilates them back —
# surgically removing any remaining thin protrusion that the petiole-trim
# opening failed to eliminate.
# Set to 0 to disable the second-pass cleanup.
LEAF_MIN_SOLIDITY = 0.90

# Solidity above which the petiole-trim opening is SKIPPED entirely. A blob
# this convex has no thin protrusion to remove, so running the aggressive
# LEAF_PETIOLE_TRIM_PX opening on it would only erode the genuine leaf body —
# and for a small leaf sitting just above MIN_LEAF_AREA_PX that erosion can
# push it below the floor and lose the leaf completely (observed on the 26.5
# A17 control top-row leaf: 8.4k px → trimmed to 7.9k → rejected). A petiole
# always creates a concavity that drops solidity below this, so skipping the
# trim for high-solidity blobs is safe: there is nothing to trim.
LEAF_PETIOLE_TRIM_SKIP_SOLIDITY = 0.93

# Maximum aspect ratio (long-side / short-side of the min-area rotated bbox)
# for a contour to be accepted as a leaf. Sticks / petiole fragments that
# survived segmentation are long-and-thin and exceed this; real leaves are
# closer to 1.5–2.5. Anything above this is rejected as non-leaf.
LEAF_MAX_ASPECT_RATIO = 3.5

# Luminance cutoff for leaf-body segmentation in the max-projection composite.
# Higher → tighter masks (excludes faint autofluorescent halo around dim
# leaves); lower → captures dim leaf edges but at the cost of looser fit.
# Well-exposed leaves typically reach ≥30 in the composite; leaf bodies in
# dimly-stained treatment conditions (e.g. metabolomics) can be as low as
# 20–30. Default 8 is safely above background noise (~0) and below all leaf
# bodies in both overexposed and underexposed datasets.
# Raise to 15–25 only if background debris is being picked up as leaves.
LEAF_SEG_THRESHOLD = 8

# Erosion (px) applied to the final per-leaf mask. Compensates for the slight
# outward boundary expansion caused by the Gaussian blur (7×7) + closing step,
# giving a pixel-accurate fit to the true leaf edge. Raise to tighten further;
# lower (or set to 0) to loosen.
#
# NOTE: when LEAF_ADAPTIVE_BOUNDARY is True (default) this fixed erosion is NOT
# used — the adaptive per-leaf boundary below replaces it.  It is kept only as
# the fallback path when adaptive refinement is disabled.
LEAF_BOUNDARY_TIGHTEN_PX = 4

# Adaptive per-leaf boundary refinement.  A single fixed erosion (above) cannot
# fit both crisp-edged leaves (which need almost no erosion) and leaves wrapped
# in a dim autofluorescent halo or a shadow shared with an overlapping
# neighbour (which need a lot).  Instead, each leaf's final edge is re-derived
# from a threshold set relative to THAT leaf's own body brightness:
#
#     T_leaf = max(LEAF_SEG_THRESHOLD, LEAF_ADAPTIVE_BOUNDARY_FRACTION × median)
#
# where `median` is the leaf interior's luminance.  Bright leaves get a high
# cutoff that strips their halo/shadow; dim leaves get a low cutoff so they are
# not eroded away.  This is what makes the boundary track the true leaf edge on
# both the clean A17 leaves and the hazy, overlapping SNIL infested leaves.
LEAF_ADAPTIVE_BOUNDARY = True
# Fraction of each leaf's interior-median luminance used as its boundary cutoff.
# 0.45 sits comfortably below leaf-body brightness (so the body is kept intact)
# but above the dim halo/shadow level (so it is excluded).  Raise to tighten
# further, lower to loosen.
LEAF_ADAPTIVE_BOUNDARY_FRACTION = 0.45

# ── Output ────────────────────────────────────────────────────────────────────
OUTPUT_DIR = "fluorescence_results"

# Auto-contrast the per-channel OVERLAY images for display. When True, each
# overlay's background grey image is contrast-stretched (background→black,
# bright leaf tissue→light grey). Disabled by default: the overlays show the
# true image brightness (raw downcast) so a dim channel like IRDye genuinely
# looks dim, rather than being artificially brightened. Metrics never use the
# display image either way.
OVERLAY_DISPLAY_AUTOCONTRAST = False

# =============================================================================
# END USER CONFIGURATION
# =============================================================================


# ─── Image loading ────────────────────────────────────────────────────────────

# Runtime-tracked bit depth of the dataset.  Set the first time an image is
# loaded.  All threshold/intensity formulas use IMG_MAX_VALUE so the same
# code works for 8-bit JPEGs (max 255) and 16-bit TIFFs (max 65535).
#
# Bio-Rad ChemiDoc MP exports 16-bit TIFFs natively from the 16-bit CCD —
# saving as TIFF preserves the full dynamic range (65,535 levels) instead of
# the 255 levels in 8-bit JPEG and avoids JPEG's lossy compression.
IMG_BIT_DEPTH: int = 8           # 8 or 16 — populated at first image load
IMG_MAX_VALUE: int = 255         # 255 (uint8) or 65535 (uint16)


def get_image_max_value(img: np.ndarray) -> int:
    """Return the maximum representable grey value for the image's dtype."""
    if img.dtype == np.uint16:
        return 65535
    return 255


def _set_global_bit_depth(img: np.ndarray) -> None:
    """Detect bit depth from the first image and store globally for the run."""
    global IMG_BIT_DEPTH, IMG_MAX_VALUE
    if img.dtype == np.uint16:
        IMG_BIT_DEPTH = 16
        IMG_MAX_VALUE = 65535
    else:
        IMG_BIT_DEPTH = 8
        IMG_MAX_VALUE = 255


def scale_8bit_threshold(threshold_8bit: int, max_value: Optional[int] = None) -> int:
    """
    Scale an 8-bit-calibrated threshold up to the current image bit depth.

    8-bit thresholds in the USER CONFIGURATION block (FIXED_CHANNEL_THRESHOLDS,
    THRESHOLD_LOW_MAX, etc.) are calibrated against the 0–255 grey-value scale.
    When the loaded images are 16-bit (e.g. TIFFs from the Bio-Rad ChemiDoc),
    these thresholds need to be scaled by 65535/255 ≈ 257 to give the same
    fractional cutoff.
    """
    if max_value is None:
        max_value = IMG_MAX_VALUE
    if max_value == 255:
        return int(threshold_8bit)
    return int(round(threshold_8bit * max_value / 255.0))


def to_display_uint8(img: np.ndarray) -> np.ndarray:
    """
    Convert any-bit-depth image to uint8 for display / OpenCV drawing.

    OpenCV's drawing functions (drawContours, putText, etc.) and matplotlib's
    imshow both expect uint8 for the standard 0–255 display path.  We only
    apply this conversion at the visualisation layer; quantitative analysis
    runs on the original-bit-depth arrays.
    """
    if img.dtype == np.uint8:
        return img
    if img.dtype == np.uint16:
        # Linear right-shift by 8 bits = divide by 256, gives the high byte.
        return (img >> 8).astype(np.uint8)
    # Float or other: clip to [0,255]
    return np.clip(img, 0, 255).astype(np.uint8)


def display_autocontrast(channel_img: np.ndarray,
                         union_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Build a contrast-stretched uint8 *display* image for an overlay.

    The plain right-shift downcast in ``to_display_uint8`` maps a dim channel
    (e.g. IRDye 800CW, where leaf tissue sits at only ~5–8 k on the 0–65535
    scale) to near-black, so the leaf body is invisible and the (correct) leaf
    boundary appears to float in empty space.  This stretches the luminance so
    background maps to 0 and typical leaf-body brightness maps to a clearly
    visible mid/high grey, making the boundary visibly track the leaf.

    Purely cosmetic: quantitative metrics and the signal-tier thresholds are
    always computed from the original ``channel_img``, never from this output.

    Stretch points are robust percentiles:
      * black point  = 40th percentile of the whole frame (≈ background, which
        dominates the image area)
      * white point  = 90th percentile of in-leaf pixels (≈ bright leaf tissue,
        below the rare saturated foci so the body isn't washed out)
    A mild gamma (0.85) lifts mid-tones so dim leaf interiors read clearly.
    """
    lum = to_luminance(channel_img).astype(np.float32)
    if union_mask is not None and int(np.count_nonzero(union_mask)) > 0:
        leaf_vals = lum[union_mask > 0]
    else:
        leaf_vals = lum.ravel()
    black = float(np.percentile(lum, 40))
    white = float(np.percentile(leaf_vals, 90))
    if white <= black:
        white = black + 1.0
    stretched = np.clip((lum - black) / (white - black), 0.0, 1.0)
    stretched = np.power(stretched, 0.85) * 255.0
    return stretched.astype(np.uint8)


def load_image_rgb(path: str) -> np.ndarray:
    """
    Load any image preserving native bit depth (uint8 for JPEG, uint16 for
    16-bit TIFFs) and return as 3-channel RGB.  Raises FileNotFoundError if
    the path can't be read.
    """
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    if img.ndim == 2:                          # grayscale → replicate to 3ch
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:                    # RGBA → RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # Preserve native bit depth — DO NOT cast to uint8.  16-bit TIFFs stay
    # uint16; 8-bit JPEGs stay uint8.  The display/segmentation layers
    # convert to uint8 explicitly when needed.
    _set_global_bit_depth(img)
    return img


def to_luminance(img: np.ndarray) -> np.ndarray:
    """
    Collapse an RGB image to a single-channel luminance image, preserving the
    native bit depth (uint8 or uint16). Uses max-across-channels because the
    imager-saved per-channel images are pseudo-coloured but the data lives in
    a single colour plane per channel, so max gives the actual signal level.
    """
    if img.ndim == 2:
        return img
    return np.max(img, axis=2).astype(img.dtype)


def _registration_gray(img: np.ndarray) -> np.ndarray:
    """8-bit view of a channel used ONLY to derive its registration leaf mask.

    Stretched between robust percentiles of the native-bit-depth luminance so
    that saturated fluorescent foci cannot compress the leaf body away (see
    REGISTER_GRAY_PCT_LO/HI). Never used for measurement.
    """
    lum = to_luminance(img).astype(np.float32)
    lo = float(np.percentile(lum, REGISTER_GRAY_PCT_LO))
    hi = float(np.percentile(lum, REGISTER_GRAY_PCT_HI))
    if hi <= lo:
        hi = lo + 1.0
    return (np.clip((lum - lo) / (hi - lo), 0.0, 1.0) * 255).astype(np.uint8)


def _registration_leafmask(gray_u8: np.ndarray) -> np.ndarray:
    """Binary leaf mask used for registration cross-correlation."""
    t, _ = cv2.threshold(gray_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    b = (gray_u8 > max(t * 0.45, 12)).astype(np.uint8)
    return cv2.morphologyEx(
        b, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)),
    )


def _ncc_best_shift(ref: np.ndarray, mov: np.ndarray) -> tuple[int, int, float]:
    """FFT normalised-cross-correlation: best (dx, dy) to align mov onto ref,
    plus the normalised peak value (0–1)."""
    H = max(ref.shape[0], mov.shape[0]); W = max(ref.shape[1], mov.shape[1])
    r = np.zeros((H, W), np.float32); r[:ref.shape[0], :ref.shape[1]] = ref
    m = np.zeros((H, W), np.float32); m[:mov.shape[0], :mov.shape[1]] = mov
    F = np.fft.rfft2(r) * np.conj(np.fft.rfft2(m))
    cc = np.fft.irfft2(F, s=(H, W))
    dy, dx = np.unravel_index(int(np.argmax(cc)), cc.shape)
    if dy > H // 2: dy -= H
    if dx > W // 2: dx -= W
    denom = np.sqrt((r ** 2).sum() * (m ** 2).sum()) + 1e-9
    return int(dx), int(dy), float(cc.max() / denom)


def register_channel_to_reference(mov_img: np.ndarray,
                                  ref_img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """
    Register one channel image (``mov_img``) into the reference channel's frame
    by a scale + translation found from leaf-mask cross-correlation.

    The Bio-Rad ChemiDoc crops each channel to a different sensor window, so the
    raw channels are offset (and occasionally differently magnified). This finds
    the scale (searched over REGISTER_SCALE_* ) and integer shift that best
    overlap the two channels' leaf masks, then warps ``mov_img`` into a canvas
    the size of ``ref_img``.

    Returns (warped_img, ncc_peak, scale). ``ncc_peak`` is the registration
    confidence (flag if < REGISTER_MIN_NCC).
    """
    ref_g = _registration_gray(ref_img)
    mov_g = _registration_gray(mov_img)
    ref_mask = _registration_leafmask(ref_g).astype(np.float32)

    best = None  # (ncc, scale, dx, dy)
    scale = REGISTER_SCALE_MIN
    while scale <= REGISTER_SCALE_MAX + 1e-9:
        mov_mask = cv2.resize(
            _registration_leafmask(mov_g), None, fx=scale, fy=scale,
            interpolation=cv2.INTER_NEAREST,
        ).astype(np.float32)
        dx, dy, ncc = _ncc_best_shift(ref_mask, mov_mask)
        if best is None or ncc > best[0]:
            best = (ncc, scale, dx, dy)
        scale += REGISTER_SCALE_STEP
    ncc, scale, dx, dy = best

    ref_h, ref_w = ref_img.shape[:2]
    # Resize the full (native-bit-depth) moving image, then translate it into
    # the reference-sized canvas.
    scaled = cv2.resize(mov_img, None, fx=scale, fy=scale,
                        interpolation=cv2.INTER_LINEAR)
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    warped = cv2.warpAffine(
        scaled, M, (ref_w, ref_h),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    return warped, ncc, scale


def register_channels(channel_images: dict[str, np.ndarray],
                      reference: str) -> tuple[dict[str, np.ndarray], dict[str, tuple]]:
    """
    Register every channel to the ``reference`` channel's frame so they all
    pixel-overlay. Returns (aligned_channels, reg_info) where reg_info maps
    each non-reference channel to (ncc, scale) for confidence reporting.
    """
    if reference not in channel_images:
        reference = next(iter(channel_images))
    ref_img = channel_images[reference]
    aligned = {reference: ref_img}
    reg_info: dict[str, tuple] = {}
    for ch_name, img in channel_images.items():
        if ch_name == reference:
            continue
        warped, ncc, scale = register_channel_to_reference(img, ref_img)
        aligned[ch_name] = warped
        reg_info[ch_name] = (ncc, scale)
    return aligned, reg_info


def _local_leaf_centroid(lum: np.ndarray, bbox: tuple,
                         pad_frac: float = 0.6) -> tuple[Optional[tuple], float]:
    """
    Find the centroid + area of the brightest leaf blob in a padded window
    around ``bbox`` in luminance image ``lum``. Returns ((cx, cy), area) in full-
    image coordinates, or (None, 0) if no blob is found.
    """
    x, y, w, h = bbox
    pad = int(pad_frac * max(w, h))
    H, W = lum.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    crop = lum[y0:y1, x0:x1]
    if crop.size == 0:
        return None, 0.0
    n = cv2.normalize(crop.astype(np.float32), None, 0, 255,
                      cv2.NORM_MINMAX).astype(np.uint8)
    t, _ = cv2.threshold(n, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw = (n > max(t * 0.5, 15)).astype(np.uint8)
    bw = cv2.morphologyEx(
        bw, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    contours, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0.0
    big = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(big))
    M = cv2.moments(big)
    if M["m00"] == 0:
        return None, 0.0
    cx = M["m10"] / M["m00"] + x0
    cy = M["m01"] / M["m00"] + y0
    return (cx, cy), area


def flag_misregistered_leaves(leaves: list[dict],
                              aligned_channels: dict[str, np.ndarray],
                              reference: str) -> None:
    """
    For every leaf × channel, check whether the channel's actual leaf blob sits
    where the (reference-derived) mask says it should. If a leaf's blob centroid
    is offset by more than MISREG_MAX_OFFSET_FRAC of the leaf width, mark that
    channel as mis-registered for that leaf (it likely shifted between
    exposures). Stores the result on each leaf as ``leaf["misreg_channels"]``
    (a set of channel names). The reference channel is always trusted.

    Channels too dim to show a blob (< MISREG_MIN_SIGNAL_AREA_FRAC of the leaf
    area) are left unflagged — a dim channel is not the same as a moved leaf.
    """
    for lf in leaves:
        lf.setdefault("misreg_channels", set())
        x, y, w, h = lf["bbox"]
        leaf_w = max(w, h)
        ref_cx, ref_cy = lf["centroid"]
        for ch_name, img in aligned_channels.items():
            if ch_name == reference:
                continue
            lum = to_luminance(img)
            cen, area = _local_leaf_centroid(lum, lf["bbox"])
            if cen is None or area < MISREG_MIN_SIGNAL_AREA_FRAC * lf["area"]:
                continue  # too dim to assess — leave as-is
            offset = float(np.hypot(cen[0] - ref_cx, cen[1] - ref_cy))
            if leaf_w > 0 and (offset / leaf_w) > MISREG_MAX_OFFSET_FRAC:
                lf["misreg_channels"].add(ch_name)


def _local_snap_shift(mask: np.ndarray, lum8: np.ndarray, bbox: tuple,
                      search: int) -> tuple[tuple, float, bool]:
    """
    Find the (dx, dy) that best snaps a leaf mask onto the bright leaf tissue in
    ``lum8`` (8-bit luminance), searching ±``search`` px. Returns
    ((dx, dy), score, hit_edge) where ``hit_edge`` is True if the best match
    sat at the edge of the search window (no good local match → the leaf likely
    moved too far or is absent in this channel).
    """
    x, y, w, h = bbox
    pad = search + 5
    H, W = lum8.shape[:2]
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    tmpl = (mask[max(0, y):y + h, max(0, x):x + w] > 0).astype(np.float32)
    search_img = lum8[y0:y1, x0:x1].astype(np.float32)
    if (tmpl.shape[0] < 5 or tmpl.shape[1] < 5
            or search_img.shape[0] < tmpl.shape[0]
            or search_img.shape[1] < tmpl.shape[1]
            or tmpl.sum() == 0):
        return (0, 0), 0.0, False
    res = cv2.matchTemplate(search_img, tmpl, cv2.TM_CCORR_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(res)
    exp = (x - x0, y - y0)              # where the template "should" sit
    dx, dy = max_loc[0] - exp[0], max_loc[1] - exp[1]
    hit_edge = (abs(dx) >= search - 1) or (abs(dy) >= search - 1)
    return (int(dx), int(dy)), float(max_val), hit_edge


def _shift_mask(mask: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return mask
    M = np.array([[1, 0, dx], [0, 1, dy]], dtype=np.float32)
    return cv2.warpAffine(mask, M, (mask.shape[1], mask.shape[0]),
                          flags=cv2.INTER_NEAREST, borderValue=0)


def _match_leaf_to_channel_leaves(ref_idx: int, ref_norm: np.ndarray,
                                  channel_leaves: list[dict],
                                  ch_norm: np.ndarray):
    """Return the channel-detected leaf corresponding to reference leaf
    ``ref_idx`` by NORMALISED grid position (robust to the channel being at a
    different crop/scale), or None if there's no confident counterpart."""
    if not channel_leaves or ch_norm.shape[0] == 0:
        return None
    target = ref_norm[ref_idx]
    dists = np.hypot(ch_norm[:, 0] - target[0], ch_norm[:, 1] - target[1])
    j = int(np.argmin(dists))
    return channel_leaves[j] if dists[j] < 0.20 else None


def refine_leaf_masks_per_channel(leaves: list[dict],
                                  aligned_channels: dict[str, np.ndarray],
                                  reference: str,
                                  reg_info: Optional[dict] = None,
                                  min_area: int = 0,
                                  max_area: int = 10 ** 9) -> None:
    """
    Give every leaf a per-channel mask that sits on that channel's ACTUAL leaf.

    * Well-registered channels (ncc ≥ REGISTER_MIN_NCC): the reference mask is
      locally snapped onto the leaf (small correction for residual offset /
      minor movement).
    * Poorly-registered channels (the whole channel is off — e.g. the tray
      shifted): the channel's OWN leaves are detected and each reference leaf is
      matched to its counterpart by grid position, so the outline is placed on
      the real leaf instead of being dropped.
    * Only if neither works is the channel flagged for that leaf.

    Stores ``leaf["channel_masks"]`` = {channel: mask}.
    """
    reg_info = reg_info or {}
    lum8 = {ch: to_display_uint8(to_luminance(img))
            for ch, img in aligned_channels.items()}

    ref_norm = _normalised_centroids(leaves)

    # The detect-and-rematch fallback + auto-flagging only run when automatic
    # disqualification is enabled. Otherwise we do local-snap only and never
    # drop anything (removal is manual). The local snap itself is always safe —
    # it only nudges a mask a few px onto its own leaf.
    channel_self_leaves: dict[str, list[dict]] = {}
    channel_self_norm: dict[str, np.ndarray] = {}
    if AUTO_DISQUALIFY_MISREGISTERED:
        for ch_name, img in aligned_channels.items():
            if ch_name == reference:
                continue
            ncc = reg_info.get(ch_name, (1.0, 1.0))[0]
            if ncc < REGISTER_MIN_NCC:
                try:
                    clvs = detect_leaves_in_channel(img, min_area, max_area)
                except Exception:
                    clvs = []
                channel_self_leaves[ch_name] = clvs
                channel_self_norm[ch_name] = _normalised_centroids(clvs)

    for idx, lf in enumerate(leaves):
        lf.setdefault("misreg_channels", set())
        lf["channel_masks"] = {}
        for ch_name, img8 in lum8.items():
            # Poorly-registered channel → match to the channel's own leaf
            # (only when auto-disqualification is on).
            if ch_name in channel_self_leaves:
                match = _match_leaf_to_channel_leaves(
                    idx, ref_norm, channel_self_leaves[ch_name],
                    channel_self_norm[ch_name])
                if match is not None:
                    lf["channel_masks"][ch_name] = match["mask"]
                    continue
                lf["misreg_channels"].add(ch_name)
                lf["channel_masks"][ch_name] = lf["mask"]
                continue

            # Local snap onto the leaf (always safe).
            (dx, dy), score, hit_edge = _local_snap_shift(
                lf["mask"], img8, lf["bbox"], REFINE_SEARCH_PX)
            if hit_edge:
                # Couldn't snap — keep the registered mask. Flag only when
                # automatic disqualification is enabled.
                if AUTO_DISQUALIFY_MISREGISTERED and ch_name != reference:
                    lf["misreg_channels"].add(ch_name)
                lf["channel_masks"][ch_name] = lf["mask"]
            else:
                lf["channel_masks"][ch_name] = _shift_mask(lf["mask"], dx, dy)


def leaf_mask_for_channel(lf: dict, channel_name: str) -> np.ndarray:
    """Return the channel-specific (locally-snapped) mask for a leaf, falling
    back to the canonical mask when refinement is off."""
    cm = lf.get("channel_masks")
    if cm and channel_name in cm:
        return cm[channel_name]
    return lf["mask"]


def make_detection_composite(channel_images: dict[str, np.ndarray]) -> np.ndarray:
    """
    Build a max-projection composite across all channels for robust leaf detection.

    Rationale: any single channel can have dim leaves (e.g. DyLight 488 in
    healthy control tissue) while another channel shows the leaf clearly
    (e.g. SYPRO Ruby). Taking the per-pixel max across every channel produces
    an image where each leaf appears bright in at least one of its source
    channels, making thresholding far more reliable than using a single
    channel alone.

    The composite is downcast to uint8 because leaf segmentation
    (LEAF_SEG_THRESHOLD, morphology kernels) is calibrated against an 8-bit
    luminance scale.  This downcast does not affect quantitative analysis —
    metrics are computed from the original-bit-depth per-channel images.
    """
    lums = []
    for img in channel_images.values():
        lums.append(to_luminance(img))
    # Align to smallest common shape (defensive — usually all match)
    min_h = min(l.shape[0] for l in lums)
    min_w = min(l.shape[1] for l in lums)
    lums = [l[:min_h, :min_w] for l in lums]
    composite = np.max(np.stack(lums, axis=0), axis=0)
    # Downcast to uint8 for segmentation regardless of input bit depth.
    composite_u8 = to_display_uint8(composite)
    # Return as 3-channel so segment_leaves' RGB path still works downstream
    return cv2.cvtColor(composite_u8, cv2.COLOR_GRAY2RGB)


# ─── Leaf segmentation ────────────────────────────────────────────────────────

def sort_leaves_grid_order(leaves: list[dict]) -> list[dict]:
    """
    Sort leaves in column-major reading order: left-to-right by COLUMN,
    top-to-bottom within each column. So L1 = top-leftmost leaf, L2 = the
    next leaf going down in the leftmost column, L3 = third leaf in that
    column, then numbering continues at the top of the next column right-
    wards, and so on.

    Columns are detected by clustering leaves whose centroid X differs by
    less than ~half the median leaf width. This is robust to grids whose
    rows are tilted (so a "row" of leaves isn't perfectly horizontal) —
    a common situation when leaves are arranged by hand on a tray.

    Predictable numbering matters because the user can reference leaves by
    number (e.g. --control-leaves "1,4,5,6") and needs to be able to
    predict which physical leaf maps to which number.
    """
    if len(leaves) <= 1:
        return list(leaves)

    # Estimate the column-gap threshold from the median leaf width.
    widths = [lf["bbox"][2] for lf in leaves]
    col_threshold = max(1.0, float(np.median(widths)) * 0.5)

    leaves_by_x = sorted(leaves, key=lambda l: l["centroid"][0])

    columns: list[list[dict]] = []
    current_col = [leaves_by_x[0]]
    col_anchor_x = leaves_by_x[0]["centroid"][0]
    for lf in leaves_by_x[1:]:
        x = lf["centroid"][0]
        if x - col_anchor_x > col_threshold:
            columns.append(current_col)
            current_col = [lf]
            col_anchor_x = x
        else:
            current_col.append(lf)
            # Anchor stays at the FIRST leaf's X so the column doesn't drift
            # as we walk right along a slightly-tilted column.
    columns.append(current_col)

    # Within each column, sort top-to-bottom.
    for col in columns:
        col.sort(key=lambda l: l["centroid"][1])

    # Flatten — column 1 first (all its leaves top-to-bottom), then column 2, …
    result: list[dict] = []
    for col in columns:
        result.extend(col)
    return result


def _distance_core_cleanup(mask: np.ndarray, core_radius: int) -> np.ndarray:
    """
    Trim thin protrusions from a leaf mask using the distance transform.

    Each pixel's distance to the nearest mask boundary is computed; pixels
    deep inside the leaf (depth > core_radius) form the "core". The core is
    then dilated by core_radius and intersected with the original mask, which
    grows the leaf body back to its original boundary but excludes any thin
    protrusion (petiole, debris bridge) that had no core points within it.

    Returns the cleaned mask. If the core is empty (whole mask is thin), the
    original mask is returned unchanged.
    """
    if core_radius <= 0:
        return mask
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    core = (dist > core_radius).astype(np.uint8) * 255
    if int(np.sum(core)) == 0:
        return mask
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * core_radius + 1, 2 * core_radius + 1),
    )
    grown = cv2.dilate(core, kernel)
    return cv2.bitwise_and(grown, mask)


def _close_without_merging(binary: np.ndarray,
                           kernel: np.ndarray) -> np.ndarray:
    """
    Morphological closing that fills gaps INSIDE each blob but can never fuse
    two blobs that were separate beforehand.

    A plain closing dilates then erodes, so two leaves lying closer together
    than the kernel width get bridged into one blob — the bridge survives the
    erosion because it is now interior. Downstream that costs a whole leaf: the
    merged blob is measured as one, and the watershed splitter does not always
    recover it (a large leaf's distance peak can swamp its smaller neighbour's).

    Here the closing is applied normally, then any component that swallowed two
    or more pre-closing components is re-separated by a watershed seeded from
    those original components. Watershed lines (-1) leave a 1-px gap along the
    join, so the leaves stay distinct. When nothing merged — the usual case —
    the plain closed result is returned untouched.
    """
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    n_pre, _ = cv2.connectedComponents((binary > 0).astype(np.uint8),
                                       connectivity=8)
    n_post, _ = cv2.connectedComponents((closed > 0).astype(np.uint8),
                                        connectivity=8)
    # Component counts include the background label, so equal counts mean
    # nothing fused. Fewer components after closing ⇒ at least one merge.
    if n_post >= n_pre or n_pre <= 2:
        return closed

    # Assign every pixel to the nearest ORIGINAL blob (a Voronoi partition of
    # the plane seeded by the pre-closing components), then keep only the closed
    # mask. Added pixels therefore belong to whichever blob they are nearest to.
    seeds = np.where(binary > 0, 0, 255).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP)
    lab = np.where(closed > 0, labels, 0).astype(np.int32)

    # Erase every pixel that touches a DIFFERENT blob's territory in its 3×3
    # neighbourhood. Both sides of each join are removed, so the resulting gap
    # is ≥1 px in all eight directions — unlike a watershed line, which stays
    # diagonally 8-connected and lets findContours fuse the pair straight back.
    pad = np.pad(lab, 1, mode="constant")
    h, w = lab.shape
    boundary = np.zeros((h, w), dtype=bool)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            if dy == 1 and dx == 1:
                continue
            shifted = pad[dy:dy + h, dx:dx + w]
            boundary |= (lab > 0) & (shifted > 0) & (lab != shifted)

    out = closed.copy()
    out[boundary] = 0
    return out


def adaptive_leaf_boundary(mask: np.ndarray,
                           lum: np.ndarray,
                           min_area: int,
                           fraction: float = LEAF_ADAPTIVE_BOUNDARY_FRACTION
                           ) -> np.ndarray:
    """
    Re-derive a leaf's boundary from a threshold relative to its OWN body
    brightness, so the edge tracks the true leaf margin regardless of how much
    dim halo / shared shadow the global threshold captured around it.

    A bright leaf gets a high cutoff (its halo, sitting well below body
    brightness, is excluded → tight boundary); a dim leaf gets a low cutoff
    (its body, only just above background, is kept → not eroded away).

    Returns the refined filled mask, or the input mask unchanged if refinement
    would drop the leaf below ``min_area`` (defensive — never lose a leaf).
    """
    # Interior median = robust body level (eroded to avoid the halo skewing it).
    interior = cv2.erode(
        mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    )
    src = interior if int(np.sum(interior > 0)) > min_area * 0.15 else mask
    body_median = float(np.median(lum[src > 0]))
    cutoff = max(float(LEAF_SEG_THRESHOLD), body_median * fraction)

    refined = ((lum > cutoff) & (mask > 0)).astype(np.uint8) * 255
    # Strip the ragged dim fringe / trichome spikes, then reconnect the body.
    refined = cv2.morphologyEx(
        refined, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    refined = cv2.morphologyEx(
        refined, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    contours, _ = cv2.findContours(refined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return mask
    big = max(contours, key=cv2.contourArea)
    out = np.zeros_like(mask)
    cv2.drawContours(out, [big], -1, 255, cv2.FILLED)
    if int(np.sum(out > 0)) < min_area:
        return mask
    return out


def _build_leaf_dict(mask: np.ndarray, min_area: int, max_area: int) -> Optional[dict]:
    """
    Build a leaf-dict entry (contour + filled mask + bbox + centroid + area)
    from a binary mask. Returns None if the mask's largest blob falls outside
    the area limits.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if not (min_area <= area <= max_area):
        return None
    filled = np.zeros_like(mask, dtype=np.uint8)
    cv2.drawContours(filled, [cnt], -1, 255, cv2.FILLED)
    x, y, w, h = cv2.boundingRect(cnt)
    return {
        "contour":  cnt,
        "mask":     filled,
        "bbox":     (x, y, w, h),
        "centroid": (x + w // 2, y + h // 2),
        "area":     area,
    }


def _trim_shadow(part_mask: np.ndarray,
                 lum: np.ndarray,
                 core_threshold: int,
                 shadow_threshold: int,
                 min_area: int) -> np.ndarray:
    """
    Remove the dim "shadow"/scatter tail from a split leaf mask.

    A leaf produced by splitting a merged blob can inherit half of the dim
    region that bridged the two leaves. We re-grow the leaf from its bright
    core (luminance > core_threshold) by geodesic dilation, but only INTO
    tissue brighter than shadow_threshold. The flat ~15-grey shadow falls
    below shadow_threshold and so is excluded, while genuine leaf tissue
    (brighter) is retained.

    Falls back to the untrimmed mask if the trim would leave too little area
    (defensive — never lose a leaf to over-trimming).
    """
    if shadow_threshold <= 0:
        return part_mask
    seed = ((lum > core_threshold) & (part_mask > 0)).astype(np.uint8) * 255
    if int(np.sum(seed > 0)) == 0:
        return part_mask
    permitted = ((lum > shadow_threshold) & (part_mask > 0)).astype(np.uint8) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    grown = seed.copy()
    for _ in range(300):                      # iterate to convergence
        nxt = cv2.bitwise_and(cv2.dilate(grown, kernel), permitted)
        if np.array_equal(nxt, grown):
            break
        grown = nxt
    # Close small intra-leaf gaps and drop thin residual tails.
    grown = cv2.morphologyEx(
        grown, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
    )
    grown = cv2.morphologyEx(
        grown, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
    )
    contours, _ = cv2.findContours(grown, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return part_mask
    big = max(contours, key=cv2.contourArea)
    trimmed = np.zeros_like(part_mask)
    cv2.drawContours(trimmed, [big], -1, 255, cv2.FILLED)
    if int(np.sum(trimmed > 0)) < min_area:
        return part_mask
    return trimmed


def _core_seeded_split(leaf: dict,
                       lum: np.ndarray,
                       min_area: int,
                       max_area: int) -> list[dict]:
    """
    Split a merged blob into leaves by seeding a watershed from bright TISSUE
    CORES rather than distance-transform centres. Robust to leaves of very
    unequal brightness and to a dim shadow bridging them (see
    SPLIT_BY_INTENSITY_CORE docs). Only acts on concave blobs; convex single
    leaves are returned unchanged.
    """
    mask = leaf["mask"]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [leaf]
    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
    solidity = (area / hull_area) if hull_area > 0 else 1.0
    if solidity > LEAF_SPLIT_MAX_SOLIDITY:
        return [leaf]                          # convex → single leaf

    # Bright cores = one confident marker per real leaf.
    core = ((lum > LEAF_SPLIT_CORE_THRESHOLD) & (mask > 0)).astype(np.uint8)
    core = cv2.morphologyEx(
        core, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
    )
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    valid_cc = [
        i for i in range(1, n_cc)
        if cc_stats[i, cv2.CC_STAT_AREA] >= LEAF_SPLIT_CORE_MIN_AREA
    ]
    if len(valid_cc) < 2:
        return [leaf]                          # only one bright leaf here

    markers = np.zeros_like(cc_labels, dtype=np.int32)
    for new_id, old_id in enumerate(valid_cc, start=2):
        markers[cc_labels == old_id] = new_id
    markers[mask == 0] = 1
    cv2.watershed(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), markers)

    split_leaves = []
    for new_id in range(2, 2 + len(valid_cc)):
        sep = ((markers == new_id) & (mask > 0)).astype(np.uint8) * 255
        sep = cv2.morphologyEx(
            sep, cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        if int(np.sum(sep > 0)) < min_area:
            continue
        sep = _trim_shadow(sep, lum, LEAF_SPLIT_CORE_THRESHOLD,
                           LEAF_SHADOW_TRIM_THRESHOLD, min_area)
        leaf_dict = _build_leaf_dict(sep, min_area, max_area)
        if leaf_dict is not None:
            split_leaves.append(leaf_dict)

    if len(split_leaves) >= 2:
        return split_leaves
    return [leaf]


def split_touching_leaves(leaf: dict,
                          min_area: int,
                          max_area: int,
                          dist_fraction: float = 0.45,
                          lum: Optional[np.ndarray] = None) -> list[dict]:
    """
    Attempt to split one leaf mask into multiple touching leaves using a
    distance-transform watershed. Returns:
      * [leaf] (unchanged) if the distance transform has only one clear
        centre, OR if no resulting fragment passes the area filter.
      * [leaf_a, leaf_b, ...] if multiple centres are found and watershed
        produces ≥2 distinct, area-valid leaves.

    Algorithm
    ---------
    1. Distance transform of the mask gives every interior pixel a "depth"
       value = its distance to the nearest boundary.
    2. Thresholding the distance map at `dist_fraction * max_dist` gives
       "sure foreground" regions deep within each leaf — one per leaf.
    3. Connected-component-labelling those regions yields one marker per
       leaf candidate.
    4. Watershed flood-fills from each marker outward, with the boundary of
       the original mask as the basin barrier. Leaves are separated at the
       narrowest waist between them.
    """
    def _core_fallback() -> list[dict]:
        # The distance-transform method gave up on this blob. If it is concave
        # (a possible merged pair) and a luminance image is available, try the
        # intensity-core-seeded split, which handles leaves of unequal
        # brightness joined through a dim shadow. Otherwise keep the blob whole.
        if SPLIT_BY_INTENSITY_CORE and lum is not None:
            core_result = _core_seeded_split(leaf, lum, min_area, max_area)
            if len(core_result) >= 2:
                return core_result
        return [leaf]

    raw_mask = leaf["mask"]
    if int(np.sum(raw_mask > 0)) == 0:
        return [leaf]

    dist = cv2.distanceTransform(raw_mask, cv2.DIST_L2, 5)
    max_dist = float(dist.max())
    if max_dist < 5:
        return _core_fallback()  # too thin for distance method

    # Sure foreground = deep regions, one per leaf candidate.
    sure_fg = (dist > dist_fraction * max_dist).astype(np.uint8)
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(
        sure_fg, connectivity=8
    )
    # CC label 0 is the background; the rest are candidate leaf centres.
    # Drop very small "centres" (noise that crept above the distance threshold).
    valid_cc = [
        i for i in range(1, n_cc)
        if cc_stats[i, cv2.CC_STAT_AREA] >= 25
    ]
    if len(valid_cc) <= 1:
        return _core_fallback()  # only one distance centre — try cores instead

    # Build watershed markers: 0 = unknown boundary, 1 = background,
    # 2…(2+len(valid_cc)-1) = leaf markers.
    markers = np.zeros_like(cc_labels, dtype=np.int32)
    for new_id, old_id in enumerate(valid_cc, start=2):
        markers[cc_labels == old_id] = new_id
    markers[raw_mask == 0] = 1  # outside leaf = background

    # cv2.watershed needs a 3-channel image. We don't have one here, so
    # synthesise from the leaf-mask intensity (anything works — watershed
    # uses the gradient of the input only to break ties at boundaries).
    img_3ch = cv2.cvtColor(raw_mask, cv2.COLOR_GRAY2BGR)
    cv2.watershed(img_3ch, markers)

    # Extract one binary mask per marker; reject masks that fall outside the
    # area filter (e.g. a thin watershed sliver).
    split_leaves = []
    for new_id in range(2, 2 + len(valid_cc)):
        sep = ((markers == new_id) & (raw_mask > 0)).astype(np.uint8) * 255
        if int(np.sum(sep > 0)) < min_area:
            continue
        leaf_dict = _build_leaf_dict(sep, min_area, max_area)
        if leaf_dict is not None:
            split_leaves.append(leaf_dict)

    if len(split_leaves) >= 2:
        return split_leaves

    return _core_fallback()


def segment_leaves(composite: np.ndarray,
                   min_area: int,
                   max_area: int) -> list[dict]:
    """
    Detect leaf objects in a composite fluorescence image.

    Strategy
    --------
    Leaves are bright objects on a near-black background.
    We threshold on max-channel luminance, run morphological
    closing to fill intra-leaf gaps (veins etc.), then filter
    contours by area.

    Returns
    -------
    List of dicts, each containing:
        contour  : OpenCV contour array
        mask     : binary uint8 mask (255 = leaf), same size as composite
        bbox     : (x, y, w, h) bounding box
        centroid : (cx, cy) centroid
        area     : contour area in pixels
    """
    lum = to_luminance(composite)
    blurred = cv2.GaussianBlur(lum, (7, 7), 0)

    # Background is true-black, so anything above LEAF_SEG_THRESHOLD is real
    # tissue. Set just above the dim autofluorescent halo present around dim
    # leaves so the segmentation boundary tracks the leaf edge rather than
    # the surrounding glow.
    _, binary = cv2.threshold(blurred, LEAF_SEG_THRESHOLD, 255, cv2.THRESH_BINARY)

    # FIRST: aggressive opening to break thin connections (e.g. petioles
    # linking leaf bodies to support sticks). This MUST happen before closing,
    # because closing fortifies narrow bridges and would otherwise prevent
    # any later step from disconnecting leaf+stick. Kernel size chosen to
    # exceed the typical petiole/leaf-base junction width but small enough
    # not to fragment dim spotty leaves (see LEAF_PRE_OPEN_KERNEL_PX docs).
    kernel_break = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (LEAF_PRE_OPEN_KERNEL_PX, LEAF_PRE_OPEN_KERNEL_PX),
    )
    broken = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_break)

    # THEN: a small closing to fill micro-gaps inside leaves without
    # reconnecting things the pre-opening just separated. Aphid-leaf bodies
    # are continuous above the threshold of 10, so a small kernel suffices.
    # Merge-guarded (see _close_without_merging) so two leaves lying closer
    # together than the kernel are not fused into one blob — which would
    # otherwise cost a whole leaf, since the watershed splitter cannot always
    # recover a small leaf joined to a large one.
    kernel_close = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (LEAF_CLOSE_KERNEL_PX, LEAF_CLOSE_KERNEL_PX))
    closed = _close_without_merging(broken, kernel_close)

    # Final small open to remove residual specks
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    cleaned = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    contours, _ = cv2.findContours(cleaned,
                                   cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    # Per-leaf petiole-stripping kernel. An opening with this kernel removes
    # protrusions narrower than ~LEAF_PETIOLE_TRIM_PX (petioles / stems) from
    # each detected leaf, while preserving the main leaf body. Stripping is
    # important because petiole tissue autofluoresces brightly in SYPRO Ruby
    # and would otherwise inflate per-leaf coverage.
    kernel_petiole = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (LEAF_PETIOLE_TRIM_PX, LEAF_PETIOLE_TRIM_PX),
    )

    leaves = []
    for cnt in contours:
        raw_area = cv2.contourArea(cnt)
        if not (min_area <= raw_area <= max_area):
            continue

        # Aspect-ratio filter: sticks and petiole fragments are long and thin
        # (aspect ratio >> 3); real leaves are close to circular (1–2.5). The
        # pre-opening above should have already disconnected sticks from
        # leaves; this step discards the stick-only blobs.
        rect = cv2.minAreaRect(cnt)
        rect_w, rect_h = rect[1]
        long_side  = max(rect_w, rect_h)
        short_side = max(min(rect_w, rect_h), 1.0)
        if (long_side / short_side) > LEAF_MAX_ASPECT_RATIO:
            continue

        # Build the raw filled mask, then strip thin attachments.
        raw_mask = np.zeros(composite.shape[:2], dtype=np.uint8)
        cv2.drawContours(raw_mask, [cnt], -1, 255, cv2.FILLED)

        # Decide whether to run the petiole-trim opening. A highly convex blob
        # (high solidity) has no thin protrusion, so the aggressive opening
        # would only erode the genuine leaf body — risking pushing a small leaf
        # below the area floor. Skip it for such blobs.
        raw_hull       = cv2.convexHull(cnt)
        raw_hull_area  = float(cv2.contourArea(raw_hull))
        raw_solidity   = (raw_area / raw_hull_area) if raw_hull_area > 0 else 1.0
        if raw_solidity >= LEAF_PETIOLE_TRIM_SKIP_SOLIDITY:
            stripped = raw_mask
        else:
            stripped = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel_petiole)
            # If the opening shrank the leaf below the area floor (i.e. it ate
            # into the body, not just a petiole), fall back to the raw mask —
            # better to keep a little petiole than lose the leaf entirely.
            if int(np.sum(stripped > 0)) < min_area:
                stripped = raw_mask

        # Take the largest surviving blob in case opening split the leaf.
        sub_contours, _ = cv2.findContours(
            stripped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        if not sub_contours:
            continue
        body_cnt = max(sub_contours, key=cv2.contourArea)
        body_area = cv2.contourArea(body_cnt)
        if not (min_area <= body_area <= max_area):
            continue

        # Rebuild the filled mask from the cleaned contour.
        mask = np.zeros(composite.shape[:2], dtype=np.uint8)
        cv2.drawContours(mask, [body_cnt], -1, 255, cv2.FILLED)

        # Second-pass cleanup: if the leaf still has significant concavity
        # (low solidity), apply distance-transform-based core re-grow to
        # surgically remove the lingering thin protrusion. This catches the
        # cases where the petiole-trim opening alone wasn't enough (e.g.
        # petioles whose tip is bright/wide enough to survive opening).
        if LEAF_MIN_SOLIDITY > 0:
            hull = cv2.convexHull(body_cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = body_area / hull_area if hull_area > 0 else 1.0
            if solidity < LEAF_MIN_SOLIDITY:
                core_r = max(1, LEAF_PETIOLE_TRIM_PX // 2)
                cleaned = _distance_core_cleanup(mask, core_r)
                # Only adopt the cleaned mask if it still has a viable leaf.
                if int(np.sum(cleaned > 0)) >= min_area * 0.5:
                    sub_contours, _ = cv2.findContours(
                        cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    if sub_contours:
                        body_cnt = max(sub_contours, key=cv2.contourArea)
                        body_area = float(cv2.contourArea(body_cnt))
                        if min_area <= body_area <= max_area:
                            mask = np.zeros_like(mask)
                            cv2.drawContours(mask, [body_cnt], -1, 255, cv2.FILLED)

        # Boundary refinement (adaptive per-leaf, or the blunt fixed erosion
        # fallback) is applied as a single final pass AFTER touching-leaf
        # splitting — see below — so that split leaves get the same treatment.
        # When adaptive is disabled, apply the fixed erosion here.
        if not LEAF_ADAPTIVE_BOUNDARY and LEAF_BOUNDARY_TIGHTEN_PX > 0:
            kernel_tight = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (LEAF_BOUNDARY_TIGHTEN_PX, LEAF_BOUNDARY_TIGHTEN_PX),
            )
            tightened = cv2.erode(mask, kernel_tight)
            tight_contours, _ = cv2.findContours(
                tightened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            if tight_contours:
                body_cnt = max(tight_contours, key=cv2.contourArea)
                tight_area = cv2.contourArea(body_cnt)
                if min_area <= tight_area <= max_area:
                    mask = tightened
                    body_area = tight_area

        x, y, w, h = cv2.boundingRect(body_cnt)

        leaves.append({
            "contour":  body_cnt,
            "mask":     mask,
            "bbox":     (x, y, w, h),
            "centroid": (x + w // 2, y + h // 2),
            "area":     body_area,
        })

    # Watershed-based splitting of touching leaves. Runs on EVERY detected
    # blob — for non-touching leaves the distance transform has only one
    # centre and the original mask is returned unchanged. For blobs whose
    # distance map has multiple deep centres (i.e. multiple touching leaves
    # whose overlapping trichome haloes survived morphology), watershed
    # splits them at the narrowest waist.
    if SPLIT_TOUCHING_LEAVES and leaves:
        expanded: list[dict] = []
        for lf in leaves:
            expanded.extend(split_touching_leaves(
                lf, min_area, max_area,
                dist_fraction=LEAF_SPLIT_DIST_FRACTION,
                lum=lum,
            ))
        leaves = expanded

    # Final boundary refinement — single pass over every leaf (split or not) so
    # each edge tracks the true leaf margin via its own body-relative threshold.
    if LEAF_ADAPTIVE_BOUNDARY and leaves:
        refined_leaves: list[dict] = []
        for lf in leaves:
            refined_mask = adaptive_leaf_boundary(lf["mask"], lum, min_area)
            rebuilt = _build_leaf_dict(refined_mask, min_area, max_area)
            refined_leaves.append(rebuilt if rebuilt is not None else lf)
        leaves = refined_leaves

    leaves.sort(key=lambda l: l["area"], reverse=True)
    if MAX_LEAVES_PER_CONDITION is not None and len(leaves) > MAX_LEAVES_PER_CONDITION:
        leaves = leaves[:MAX_LEAVES_PER_CONDITION]

    # Relative-size outlier filter: leaves much smaller than the median of
    # surviving candidates are likely fragments or debris that slipped past
    # the absolute floor. Needs >=3 candidates for a meaningful median.
    if (LEAF_RELATIVE_MIN_AREA_FRACTION > 0
            and len(leaves) >= 3):
        median_area = float(np.median([lf["area"] for lf in leaves]))
        rel_floor   = LEAF_RELATIVE_MIN_AREA_FRACTION * median_area
        leaves = [lf for lf in leaves if lf["area"] >= rel_floor]

    # Sort in column-major reading order (left→right by column, top→bottom
    # within column) so leaf numbers match what the user sees on the overlay.
    leaves = sort_leaves_grid_order(leaves)

    return leaves


def detect_leaves_in_channel(channel_img: np.ndarray,
                             min_area: int,
                             max_area: int) -> list[dict]:
    """
    Detect leaves in a SINGLE channel's own image (per-channel analysis).

    Builds a one-channel detection image (the same uint8 downcast used for the
    composite) and runs the standard segmentation, so the returned masks/
    contours live in this channel's own coordinate frame and line up exactly
    with the channel image used for the metrics and overlay.
    """
    detection_img = make_detection_composite({"_": channel_img})
    return segment_leaves(detection_img, min_area, max_area)


def _normalised_centroids(leaves: list[dict]) -> np.ndarray:
    """Centroids scaled into [0,1]×[0,1] by the leaf-set's own extent, so two
    channels at different crops/scales become comparable for matching."""
    if not leaves:
        return np.zeros((0, 2), dtype=np.float32)
    cs = np.array([lf["centroid"] for lf in leaves], dtype=np.float32)
    mn = cs.min(axis=0)
    rng = np.maximum(cs.max(axis=0) - mn, 1.0)
    return (cs - mn) / rng


def number_leaves_against_reference(channel_leaves: dict[str, list[dict]],
                                    reference_channel: str) -> None:
    """
    Assign each leaf a ``leaf_number`` so that the same grid position carries
    the same number across channels, using ``reference_channel`` as the
    canonical layout. Matching is by NORMALISED grid position (robust to the
    channels being cropped/scaled differently), nearest-neighbour, one-to-one.

    The reference channel is numbered 1..N in grid order. Each other channel's
    leaves are matched to the nearest unused reference position; any extra
    leaves that find no free match get fresh numbers appended after N.
    Mutates the leaf dicts in place (sets ``leaf_number``).
    """
    ref_leaves = channel_leaves.get(reference_channel, [])
    for i, lf in enumerate(ref_leaves):
        lf["leaf_number"] = i + 1
    ref_norm = _normalised_centroids(ref_leaves)
    n_ref = len(ref_leaves)

    for ch_name, leaves in channel_leaves.items():
        if ch_name == reference_channel:
            continue
        norm = _normalised_centroids(leaves)
        used = set()
        next_extra = n_ref
        for j, lf in enumerate(leaves):
            best_k, best_d = None, None
            for k in range(n_ref):
                if k in used:
                    continue
                d = float(np.hypot(*(norm[j] - ref_norm[k]))) if n_ref else 1e9
                if best_d is None or d < best_d:
                    best_d, best_k = d, k
            # Accept the match only if it is reasonably close in grid space;
            # otherwise this leaf has no counterpart in the reference.
            if best_k is not None and best_d is not None and best_d < 0.25:
                lf["leaf_number"] = best_k + 1
                used.add(best_k)
            else:
                next_extra += 1
                lf["leaf_number"] = next_extra


# ─── Condition assignment ─────────────────────────────────────────────────────

# ─── Fluorescence metrics ─────────────────────────────────────────────────────

def filter_signal_clusters(mask: np.ndarray,
                           min_cluster_size: int) -> np.ndarray:
    """
    Drop connected components smaller than `min_cluster_size` from a binary
    mask. Suppresses isolated noise speckles while preserving multi-pixel
    biological structures.

    Uses 8-connectivity (diagonal neighbours count) so that an L-shape or
    diagonal pair of bright pixels still counts as a 2-pixel cluster.
    """
    if min_cluster_size <= 1:
        return mask
    if not np.any(mask):
        return mask
    mask_u8 = (mask > 0).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_u8, connectivity=8
    )
    if n_labels <= 1:
        return mask
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= min_cluster_size
    keep[0] = False  # background label is always rejected
    return keep[labels].astype(mask.dtype)


def fluorescence_metrics(channel_img: np.ndarray,
                         leaf_mask: np.ndarray,
                         threshold: int,
                         mid_threshold: int,
                         high_threshold: int) -> dict:
    """
    Compute fluorescence statistics for one channel in one leaf.

    When USE_THRESHOLD_RELATIVE_INTENSITY is True (default), the three
    intensity-aggregating metrics use each pixel's EXCESS above the low
    threshold rather than its absolute grey value. Control then sits at
    near-zero by construction (which is biologically correct — Control by
    definition has no signal above noise).

    Returns
    -------
    pct_cover            : % of leaf pixels above low threshold
    pct_cover_mid        : % above mid threshold
    pct_cover_high       : % above high threshold
    mean_fluor_intensity : mean of low-tier pixel intensities.
                             threshold-relative: mean of (px − low_threshold)
                             absolute        : mean of px
    integrated_density   : sum of low-tier pixel intensities.
                             threshold-relative: sum of (px − low_threshold)
                             absolute        : sum of px
    weighted_coverage    : area × brightness composite, 0–100.
                             threshold-relative: ID / (area × (M − low_threshold))
                             absolute        : ID / (area × M)
                             where M = IMG_MAX_VALUE (255 for 8-bit images,
                             65535 for 16-bit).  The percentage scaling makes
                             the metric dimensionless and comparable across
                             bit depths.
    p50_intensity        : median pixel intensity within the leaf mask
    p75_intensity        : 75th percentile within leaf
    p95_intensity        : 95th percentile within leaf (robust "peak signal")
    """
    max_value = get_image_max_value(channel_img)
    lum = to_luminance(channel_img).astype(np.float32)

    leaf_px_mask = leaf_mask > 0
    total_leaf_px = int(np.sum(leaf_px_mask))

    if total_leaf_px == 0:
        return dict(
            pct_cover=0.0, pct_cover_mid=0.0, pct_cover_high=0.0,
            mean_fluor_intensity=0.0, integrated_density=0.0,
            weighted_coverage=0.0,
            p50_intensity=0.0, p75_intensity=0.0, p95_intensity=0.0,
        )

    leaf_vals = lum[leaf_px_mask]

    # Cumulative tier masks: high ⊆ mid ⊆ low
    low_mask  = leaf_px_mask & (lum > threshold)
    mid_mask  = leaf_px_mask & (lum > mid_threshold)
    high_mask = leaf_px_mask & (lum > high_threshold)

    # Connected-component (cluster) filter — discard small "salt-and-pepper"
    # noise speckles that pass the threshold by chance. Applied independently
    # per tier (a cluster too small for the high tier may still survive in
    # the low tier where it's part of a larger bright patch).
    if MIN_SIGNAL_CLUSTER_PX > 1:
        low_mask  = filter_signal_clusters(low_mask,  MIN_SIGNAL_CLUSTER_PX)
        mid_mask  = filter_signal_clusters(mid_mask,  MIN_SIGNAL_CLUSTER_PX)
        high_mask = filter_signal_clusters(high_mask, MIN_SIGNAL_CLUSTER_PX)

    low_vals = lum[low_mask]
    n_low    = len(low_vals)

    pct_cover      = (int(np.sum(low_mask))  / total_leaf_px) * 100.0
    pct_cover_mid  = (int(np.sum(mid_mask))  / total_leaf_px) * 100.0
    pct_cover_high = (int(np.sum(high_mask)) / total_leaf_px) * 100.0

    if USE_THRESHOLD_RELATIVE_INTENSITY:
        # Threshold-relative: each pixel contributes (intensity - threshold),
        # i.e. its EXCESS over the noise floor. A pixel sitting just above the
        # threshold contributes ~0 rather than its full grey value, which is
        # what makes Control's intensity-aggregating metrics drop to near-zero.
        # The denominator is also adjusted to (max_value - threshold) so the
        # units stay 0–100 (= fraction of max possible excess) regardless of
        # bit depth.
        excess_vals = np.maximum(low_vals - threshold, 0.0)
        mean_fluor          = float(excess_vals.mean()) if n_low > 0 else 0.0
        integrated_density  = float(excess_vals.sum())
        max_excess_per_px   = max(max_value - threshold, 1)
        weighted_coverage   = (
            integrated_density / (total_leaf_px * max_excess_per_px) * 100.0
        )
    else:
        # Absolute-intensity mode: each pixel contributes its full grey value.
        mean_fluor          = float(low_vals.mean()) if n_low > 0 else 0.0
        integrated_density  = float(low_vals.sum())
        weighted_coverage   = (
            integrated_density / (total_leaf_px * float(max_value)) * 100.0
        )

    # Percentile intensities are computed over the FULL leaf (incl. dim pixels
    # that fall below threshold). This captures the leaf-wide intensity
    # distribution — a strain whose leaves are uniformly brighter will have
    # higher percentiles even if its % cover is similar.
    p50 = float(np.percentile(leaf_vals, 50))
    p75 = float(np.percentile(leaf_vals, 75))
    p95 = float(np.percentile(leaf_vals, 95))

    return dict(
        pct_cover            = round(pct_cover,           3),
        pct_cover_mid        = round(pct_cover_mid,       3),
        pct_cover_high       = round(pct_cover_high,      3),
        mean_fluor_intensity = round(mean_fluor,          2),
        integrated_density   = round(integrated_density,  1),
        weighted_coverage    = round(weighted_coverage,   4),
        p50_intensity        = round(p50, 1),
        p75_intensity        = round(p75, 1),
        p95_intensity        = round(p95, 1),
    )


# ─── Batch analysis ───────────────────────────────────────────────────────────

def analyse_all(channel_images: dict[str, np.ndarray],
                channel_leaves: dict[str, list[dict]],
                channel_thresholds: dict[str, tuple]) -> pd.DataFrame:
    """
    Run fluorescence_metrics for every (channel, leaf) combination using
    per-channel (low, mid, high) thresholds.

    Each channel has its OWN detected leaves (in that channel's frame). Rows
    are keyed by ``leaf_number`` (assigned by grid position against the
    reference channel), so a given row gathers each channel's measurement of
    the same physical leaf. Where a channel did not detect a leaf, that
    channel's columns are left blank (NaN) for that leaf_number.

    Returns a tidy DataFrame with one row per leaf_number.
    """
    # Collect every leaf_number seen across channels.
    rows: dict[int, dict] = {}
    condition = "Unknown"
    for ch_name, leaves in channel_leaves.items():
        ch_img = channel_images.get(ch_name)
        if ch_img is None:
            continue
        low_t, mid_t, high_t = channel_thresholds[ch_name]
        for lf in leaves:
            n = lf.get("leaf_number", 0)
            condition = lf.get("condition", condition)
            row = rows.setdefault(n, {
                "condition":   lf.get("condition", "Unknown"),
                "session":     lf.get("session", ""),
                "leaf_number": n,
            })
            # Skip channels where this leaf is mis-registered (it moved between
            # exposures): leave those columns blank rather than measure the
            # wrong patch of image.
            if ch_name in lf.get("misreg_channels", set()):
                continue
            ch_mask = leaf_mask_for_channel(lf, ch_name)
            row[f"{ch_name}__leaf_area_px"] = float(np.count_nonzero(ch_mask))
            metrics = fluorescence_metrics(
                ch_img, ch_mask, low_t, mid_t, high_t
            )
            for metric_name, value in metrics.items():
                row[f"{ch_name}__{metric_name}"] = value

    # Provide a representative leaf_area_px column (mean of channel areas) for
    # backward compatibility with summaries that expect it.
    records = []
    for n, row in rows.items():
        areas = [v for k, v in row.items() if k.endswith("__leaf_area_px")]
        row["leaf_area_px"] = round(float(np.mean(areas)), 1) if areas else 0.0
        records.append(row)

    df = pd.DataFrame(records)
    if not df.empty:
        df.sort_values(["condition", "leaf_number"], inplace=True)
        df.reset_index(drop=True, inplace=True)
    return df


# ─── Visualisation helpers ────────────────────────────────────────────────────

# Hand-picked base palette — used as-is when there are ≤5 conditions so the
# colours stay legible and consistent across runs. For datasets with more
# conditions (e.g. Freya's multi-day mixed-treatment experiments with 7+
# conditions), get_condition_colors() falls back to a perceptually-ordered
# matplotlib colormap (tab10 / tab20) that cycles cleanly.
CONDITION_PALETTE = ["#4c8eda", "#e05c5c", "#58c085", "#e6a23c", "#9b59b6"]


def get_condition_colors(n_conditions: int) -> list[str]:
    """
    Return a list of `n_conditions` colours for bar plots, scatter and overlays.
    Uses the hand-picked CONDITION_PALETTE when N ≤ 5, otherwise switches to
    tab10 (≤10) or tab20 (≤20) so every condition is distinguishable.
    """
    if n_conditions <= len(CONDITION_PALETTE):
        return CONDITION_PALETTE[:n_conditions]
    # Falls back to matplotlib's perceptually-ordered tab10/tab20
    cmap_name = "tab10" if n_conditions <= 10 else "tab20"
    cmap = plt.get_cmap(cmap_name)
    return [matplotlib.colors.to_hex(cmap(i % cmap.N)) for i in range(n_conditions)]


def save_combined_overlay(channel_img: np.ndarray,
                          leaves: list[dict],
                          threshold: int,
                          mid_threshold: int,
                          high_threshold: int,
                          condition: str,
                          channel_name: str,
                          output_dir: str,
                          strain: str = "") -> str:
    """
    Render ALL leaves for one (condition, channel) onto a single figure.

    Three-tier intensity overlay: low (green), mid (orange), high (red)
    nested fluorescence contours within each leaf, leaf body in light blue,
    plus per-leaf labels. Title is "{strain} — {condition} — {channel}"
    (strain is omitted from both title and filename if empty).
    """
    lum = to_luminance(channel_img).astype(np.float32)

    # Union of all leaf masks — used both to dim off-leaf regions and (below)
    # to set the display contrast window from in-leaf brightness. Uses each
    # leaf's channel-specific (locally-snapped) mask so the overlay matches the
    # exact region measured in this channel.
    union_mask = np.zeros(lum.shape[:2], dtype=np.uint8)
    for lf in leaves:
        union_mask = cv2.bitwise_or(union_mask, leaf_mask_for_channel(lf, channel_name))

    # For visualisation only, build a uint8 display image (OpenCV drawing
    # primitives and matplotlib's imshow expect 8-bit).  The original-bit-depth
    # array `channel_img` is still used for the threshold comparisons below so
    # the overlay reflects exactly what the metrics measured.
    if OVERLAY_DISPLAY_AUTOCONTRAST:
        # Contrast-stretch so dim channels (IRDye) show the leaf clearly and
        # the boundary visibly tracks the tissue rather than floating in black.
        display_src = display_autocontrast(channel_img, union_mask)
    else:
        display_src = to_display_uint8(channel_img)
    if display_src.ndim == 2:
        display_img = cv2.cvtColor(display_src, cv2.COLOR_GRAY2BGR)
    else:
        display_img = cv2.cvtColor(display_src, cv2.COLOR_RGB2BGR)

    # Dim non-leaf regions so the viewer can clearly distinguish "what's in the
    # mask" from "what's just in the source image". Support sticks, debris and
    # other off-leaf bright objects will be dimmed; anything still bright is
    # being included in the per-leaf measurement.
    outside = union_mask == 0
    display_img[outside] = (display_img[outside].astype(np.float32) * 0.20).astype(np.uint8)

    # BGR colours
    COLOR_LOW   = (0, 200, 0)      # green
    COLOR_MID   = (0, 165, 255)    # orange
    COLOR_HIGH  = (0, 0, 255)      # red
    COLOR_LEAF  = (255, 130, 60)   # light blue
    COLOR_LABEL = (255, 255, 255)  # white

    COLOR_MISREG = (255, 0, 255)   # magenta — leaf mis-registered in this channel

    for lf in leaves:
        leaf_mask = leaf_mask_for_channel(lf, channel_name)
        leaf_px_mask = leaf_mask > 0

        # If this leaf is mis-registered in THIS channel (it moved between
        # exposures), it was excluded from the measurement — draw it in magenta
        # with an ✗ and skip the signal tiers so the overlay matches the CSV.
        if channel_name in lf.get("misreg_channels", set()):
            mr_contours, _ = cv2.findContours(
                leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(display_img, mr_contours, -1, COLOR_MISREG, 2)
            cx, cy = lf["centroid"]
            cv2.putText(
                display_img, f"L{lf.get('leaf_number','?')} X",
                (max(cx - 28, 5), max(cy - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_MISREG, 2, cv2.LINE_AA,
            )
            continue

        # Per-tier signal masks — same cluster-size filter as the metrics so
        # what you see in the overlay matches what's measured in the CSV.
        low_mask  = leaf_px_mask & (lum > threshold)
        mid_mask  = leaf_px_mask & (lum > mid_threshold)
        high_mask = leaf_px_mask & (lum > high_threshold)
        if MIN_SIGNAL_CLUSTER_PX > 1:
            low_mask  = filter_signal_clusters(low_mask,  MIN_SIGNAL_CLUSTER_PX)
            mid_mask  = filter_signal_clusters(mid_mask,  MIN_SIGNAL_CLUSTER_PX)
            high_mask = filter_signal_clusters(high_mask, MIN_SIGNAL_CLUSTER_PX)

        # Low tier (green) — drawn first (outermost ring)
        contours, _ = cv2.findContours(
            low_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(display_img, contours, -1, COLOR_LOW, 1)

        # Mid tier (orange)
        contours, _ = cv2.findContours(
            mid_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(display_img, contours, -1, COLOR_MID, 2)

        # High tier (red) — drawn last so brightest spots stand out
        contours, _ = cv2.findContours(
            high_mask.astype(np.uint8),
            cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        cv2.drawContours(display_img, contours, -1, COLOR_HIGH, 2)

        # Leaf boundary
        leaf_contours, _ = cv2.findContours(
            leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(display_img, leaf_contours, -1, COLOR_LEAF, 2)

        # Per-leaf label
        cx, cy = lf["centroid"]
        label = f"L{lf.get('leaf_number', '?')}"
        cv2.putText(
            display_img, label, (max(cx - 25, 5), max(cy - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_LABEL, 2, cv2.LINE_AA,
        )

    display_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
    h, w = display_rgb.shape[:2]
    fig_w = 18
    fig_h = max(4, fig_w * h / max(w, 1))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(display_rgb)
    ax.axis("off")

    title_prefix = f"{strain} — " if strain else ""
    scale_str = f"0–{IMG_MAX_VALUE} scale, {IMG_BIT_DEPTH}-bit"
    title = (
        f"{title_prefix}{condition} — {channel_name}\n"
        f"Intensity thresholds: low >{threshold}   mid >{mid_threshold}   "
        f"high >{high_threshold}   ({scale_str})"
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=15)

    # Tier legend
    handles = [
        matplotlib.patches.Patch(color=(60/255, 130/255, 255/255), label="Leaf body"),
        matplotlib.patches.Patch(color=(0, 200/255, 0),          label=f"Low signal (>{threshold})"),
        matplotlib.patches.Patch(color=(255/255, 165/255, 0),    label=f"Mid signal (>{mid_threshold})"),
        matplotlib.patches.Patch(color=(255/255, 0, 0),          label=f"High signal (>{high_threshold})"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.85)

    fname_prefix = f"{strain}_" if strain else ""
    filename = f"overlay_{fname_prefix}{condition}_{channel_name.replace(' ', '_')}.png"
    filepath = os.path.join(output_dir, filename)
    fig.tight_layout()
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return filepath


# ─── Parameters sheet ─────────────────────────────────────────────────────────

def save_parameters_sheet(channel_thresholds: dict,
                          leaf_counts: dict,
                          out_path: str,
                          strain: str = "",
                          bg_levels: Optional[dict] = None,
                          control_selection: Optional[dict] = None,
                          threshold_caps_applied: Optional[dict] = None,
                          session_thresholds: Optional[dict] = None,
                          sessions_per_condition: Optional[dict] = None,
                          used_fixed: Optional[bool] = None) -> None:
    """
    Write a plain-text summary of every parameter used in this run —
    segmentation settings, threshold derivation method, derived per-channel
    cutoffs, and leaf counts. Intended as a drop-in record for the methods
    section of a write-up and for reproducibility.
    """
    from datetime import datetime

    p_low, p_mid, p_high = CONTROL_PERCENTILES
    # What this run ACTUALLY used, which can differ from the script default
    # (multi-session runs force control-derived cutoffs).
    if used_fixed is None:
        used_fixed = USE_FIXED_THRESHOLDS
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    bar = "=" * 72
    dash = "-" * 72

    lines: list[str] = []
    add = lines.append

    add(bar)
    add("  AUTOFLUORESCENCE ANALYSIS — PARAMETERS SHEET")
    add(bar)
    add(f"Generated: {now}")
    add("")

    add("INPUTS")
    add(dash)
    add(f"  Base directory:    {BASE_DIR}")
    add(f"  Output directory:  {OUTPUT_DIR}")
    add(f"  Plant strain:      {strain or '(none detected)'}")
    add("  Condition folders:")
    for folder, display in CONDITION_FOLDERS.items():
        marker = "  (MIXED treatment)" if "+" in folder else ""
        add(f"    {folder:14} -> {display}{marker}")
    mixed = [c for c in CONDITION_FOLDERS if "+" in c]
    if mixed:
        add("")
        add(f"  Mixed-treatment conditions detected ({len(mixed)}):")
        add(f"    {', '.join(mixed)}")
        add("    The '+' in the folder name indicates a multi-treatment")
        add("    experiment (e.g. 'PS01+n116' = PS01 applied on day 1,")
        add("    n116 on day 2). All conditions are analysed identically;")
        add("    interpretation of the comparisons is the experimenter's.")
    add("  Channels analysed:")
    for short_name, pattern in CHANNEL_PATTERNS.items():
        add(f"    {short_name:14} (filename pattern: '{pattern}')")
    add("")

    add("LEAVES DETECTED")
    add(dash)
    for cond, n in leaf_counts.items():
        sess = (sessions_per_condition or {}).get(cond) or []
        pooled = f"   (pooled over {len(sess)} sessions)" if len(sess) > 1 else ""
        add(f"  {cond:14}  n = {n}{pooled}")
    add("")

    if sessions_per_condition and any(
            len(v) > 1 for v in sessions_per_condition.values()):
        add("IMAGING SESSIONS (REPLICATES)")
        add(dash)
        add("A condition photographed more than once contributes one set of")
        add("leaves per capture. The leaves are pooled as independent")
        add("replicates, so n is the number of LEAVES, not of images.")
        add("")
        add("Acquisition settings are identical across sessions (the number in")
        add("a filename is the capture DATE, not an exposure time), so grey")
        add("values from different sessions are already on a common scale.")
        add("ONE set of tier cutoffs is therefore applied to all of them.")
        add("")
        add("Cutoffs are deliberately NOT re-derived per session. If one batch")
        add("of plants is dimmer on average, that is a real difference between")
        add("batches; re-zeroing each session against its own control would")
        add("subtract precisely the signal being measured, and neither imaging")
        add("date is a privileged reference.")
        add("")
        for cond, sess in sessions_per_condition.items():
            add(f"  {cond}")
            for s in sess:
                add(f"    - {s}")
        if session_thresholds and len(session_thresholds) > 1:
            add("")
            add(f"Per-session thresholds (grey value, 0-{IMG_MAX_VALUE}):")
            for sk, th in session_thresholds.items():
                add(f"  session '{sk}'")
                for ch, (lo, mid, hi) in th.items():
                    add(f"    {ch:16}  low > {lo:6d}   mid > {mid:6d}   "
                        f"high > {hi:6d}")
        add("")

    add("LEAF SEGMENTATION")
    add(dash)
    add("Segmentation runs on a max-projection composite built across all")
    add("channels (each leaf is bright in at least one channel), then a")
    add("morphological pipeline is applied to isolate leaf bodies from")
    add("support sticks, petioles and debris.")
    add("")
    add(f"  LEAF_SEG_THRESHOLD          = {LEAF_SEG_THRESHOLD}")
    add("    Luminance cutoff (0-255) on the composite for raw leaf detection.")
    add("    Applied to the 8-bit-downcast detection composite regardless of")
    add("    the input bit depth, so the same value works for 8/16-bit images.")
    add("    Above the dim background halo, below dim leaf body.")
    add("")
    add(f"  Pre-opening kernel          = {LEAF_PRE_OPEN_KERNEL_PX} px (ellipse)")
    add("    Aggressive opening BEFORE closing — breaks thin connections")
    add("    (petioles, leaf-stick links) before closing can fortify them.")
    add("")
    add("  Closing kernel              = 15 px (ellipse)")
    add("    Small closing fills micro-gaps within leaves without")
    add("    reconnecting separated objects.")
    add("")
    add("  Post-closing opening kernel = 5 px (ellipse)")
    add("    Removes residual specks / dust.")
    add("")
    add(f"  MIN_LEAF_AREA_PX            = {MIN_LEAF_AREA_PX:,}")
    add("    Minimum contour area for a blob to be considered a leaf.")
    add("")
    add(f"  MAX_LEAF_AREA_PX            = {MAX_LEAF_AREA_PX:,}")
    add("    Maximum contour area — rejects huge merged blobs.")
    add("")
    add(f"  LEAF_RELATIVE_MIN_AREA_FRACTION = {LEAF_RELATIVE_MIN_AREA_FRACTION}")
    add("    After the absolute filter, candidates smaller than this fraction")
    add("    of the per-condition median leaf area are also rejected. Catches")
    add("    fragments that slip past the absolute floor without losing real")
    add("    small leaves in datasets that genuinely have smaller leaves.")
    add("")
    cap_str = "no cap (all detected leaves kept)" if MAX_LEAVES_PER_CONDITION is None else str(MAX_LEAVES_PER_CONDITION)
    add(f"  MAX_LEAVES_PER_CONDITION    = {cap_str}")
    cap_desc = ("    All candidate blobs above area threshold are retained."
                if MAX_LEAVES_PER_CONDITION is None
                else "    Largest N candidate blobs retained per condition.")
    add(cap_desc)
    add("")
    add(f"  LEAF_MAX_ASPECT_RATIO       = {LEAF_MAX_ASPECT_RATIO}")
    add("    Min-area rotated-bbox aspect ratio cap — rejects stick-shaped blobs.")
    add("")
    add(f"  LEAF_PETIOLE_TRIM_PX        = {LEAF_PETIOLE_TRIM_PX}")
    add("    Diameter of per-leaf morphological opening applied to each leaf")
    add("    mask as a final petiole-stripping pass.")
    add("")
    add(f"  LEAF_MIN_SOLIDITY           = {LEAF_MIN_SOLIDITY}")
    add("    If a leaf's solidity (area / convex-hull area) falls below this,")
    add("    a second-pass distance-transform cleanup is applied that re-grows")
    add("    only from the leaf's deep interior — surgically removes residual")
    add("    petiole tails or attached debris that the opening missed.")
    add("    Set to 0 to disable this second pass.")
    add("")
    if LEAF_ADAPTIVE_BOUNDARY:
        add(f"  LEAF_ADAPTIVE_BOUNDARY      = True (fraction = "
            f"{LEAF_ADAPTIVE_BOUNDARY_FRACTION})")
        add("    Final boundary pass. Each leaf's edge is re-derived from a")
        add("    threshold set to this fraction of THAT leaf's own interior-")
        add("    median luminance (floored at LEAF_SEG_THRESHOLD). Bright leaves")
        add("    get a high cutoff that strips their dim autofluorescent halo or")
        add("    a shadow shared with an overlapping neighbour; dim leaves get a")
        add("    low cutoff so they are not eroded away. Replaces the fixed")
        add("    LEAF_BOUNDARY_TIGHTEN_PX erosion, which could not fit both")
        add("    crisp and hazy leaves with a single value.")
    else:
        add(f"  LEAF_BOUNDARY_TIGHTEN_PX    = {LEAF_BOUNDARY_TIGHTEN_PX}")
        add("    Final per-leaf erosion to pull the mask edge inward and remove")
        add("    any residual autofluorescent halo.")
    add("")

    if used_fixed:
        add("INTENSITY-TIER THRESHOLDS (FIXED, per channel)")
        add(dash)
        add(f"Fixed mode — the per-channel low / mid / high")
        add(f"cutoffs were read directly from FIXED_CHANNEL_THRESHOLDS at the")
        add(f"top of the script. The Control condition was NOT consulted for")
        add(f"threshold derivation, which keeps cutoffs identical across runs")
        add(f"and immune to overexposed control leaves.")
        add("")
        add(f"  Fallback (channel not in FIXED_CHANNEL_THRESHOLDS): "
            f"{FALLBACK_FLUOR_THRESHOLDS}")
        add("")
    else:
        add("INTENSITY-TIER THRESHOLDS (DATA-DERIVED)")
        add(dash)
        add(f"Per-channel low / mid / high intensity cutoffs are computed at runtime")
        add(f"from the distribution of in-leaf pixel intensities in the")
        add(f"{CONTROL_CONDITION_NAME} condition. Each cutoff is a percentile of the")
        add(f"Control pixel pool — pixels above the low cutoff occur in")
        add(f"<= {100 - p_low:g}% of healthy leaf tissue, above mid in <= {100 - p_mid:g}%,")
        add(f"above high in <= {100 - p_high:g}%.")
        add("")
        add(f"  Reference condition:        {CONTROL_CONDITION_NAME}")
        add(f"  Percentiles:                low = {p_low:g}th, "
            f"mid = {p_mid:g}th, high = {p_high:g}th")
        add(f"  Interior-erosion (px):      {THRESHOLD_INTERIOR_ERODE_PX}")
        add(f"    Control masks are eroded inward by this much before sampling")
        add(f"    pixels for percentile computation. This excludes bright edge")
        add(f"    trichome / halo zones that would otherwise inflate the cutoffs.")
        add(f"  Saturation clip:            >= {THRESHOLD_SATURATION_CLIP}")
        add(f"    Pixels at or above this grey value are dropped from the Control")
        add(f"    pool — saturated pixels carry no usable intensity information.")
        add(f"    Lower to 150–180 if Control leaves appear uniformly overexposed.")
        add(f"  Threshold ceiling (THRESHOLD_LOW_MAX):  {THRESHOLD_LOW_MAX}")
        add(f"  Threshold ceiling (THRESHOLD_MID_MAX):  {THRESHOLD_MID_MAX}")
        add(f"  Threshold ceiling (THRESHOLD_HIGH_MAX): {THRESHOLD_HIGH_MAX}")
        add(f"    Hard caps applied after percentile derivation. Set to 255 to")
        add(f"    disable. Useful when controls are overexposed and SATURATION_CLIP")
        add(f"    alone cannot bring the derived thresholds into a useful range.")
        add(f"  Fallback (Control unavailable): {FALLBACK_FLUOR_THRESHOLDS}")
        add("")
    # ── Control leaf selection ──
    if control_selection is not None:
        add(f"  Control-leaf outlier filter (MAD threshold): "
            f"{CONTROL_LEAF_OUTLIER_MAD}")
        add(f"  Selection method:           {control_selection.get('reason', 'n/a')}")
        kept_nums   = control_selection.get("kept", [])
        reject_info = control_selection.get("rejected", [])
        used_label = "considered (NOT used in fixed mode)" \
            if used_fixed else "used for threshold pool"
        add(f"  Control leaves {used_label} "
            f"({len(kept_nums)} of "
            f"{len(kept_nums) + len(reject_info)}): "
            f"{kept_nums if kept_nums else 'none'}")
        if reject_info:
            add("  Excluded Control leaves:")
            for n, r in reject_info:
                add(f"    L{n}: {r}")
        add("")
    add("Derived thresholds (this run):")
    add(f"  {'Channel':16}  {'Low':>5}  {'Mid':>5}  {'High':>5}  {'Notes':}")
    for ch_name, (low, mid, high) in channel_thresholds.items():
        cap_note = ""
        if threshold_caps_applied and ch_name in threshold_caps_applied:
            rl, rm, rh = threshold_caps_applied[ch_name]
            parts = []
            if low != rl:  parts.append(f"low {rl}→{low}")
            if mid != rm:  parts.append(f"mid {rm}→{mid}")
            if high != rh: parts.append(f"high {rh}→{high}")
            cap_note = "  ⚠ CAPPED (" + ", ".join(parts) + ")"
        add(f"  {ch_name:16}  >{low:>4}  >{mid:>4}  >{high:>4}{cap_note}")
    add("")
    add(f"Units: {IMG_BIT_DEPTH}-bit grey value (0-{IMG_MAX_VALUE} digital number, a.u.).")
    if IMG_BIT_DEPTH != 8:
        add(f"      Source thresholds in the config block are 8-bit-calibrated;")
        add(f"      effective values shown above are scaled by ×{IMG_MAX_VALUE/255:.0f}")
        add(f"      to match the loaded {IMG_BIT_DEPTH}-bit images.")
    add("")

    add("BACKGROUND SUBTRACTION")
    add(dash)
    if APPLY_BACKGROUND_SUBTRACTION and bg_levels:
        add("For each (condition, channel) image, the median luminance of")
        add("non-leaf pixels was taken as the sensor / dark-noise floor and")
        add("subtracted from the whole image before threshold derivation and")
        add("metric computation. This corrects for elevated baseline from")
        add("high-gain acquisitions and makes thresholds reflect signal above")
        add("noise rather than signal plus noise.")
        add("")
        add(f"  Enabled (APPLY_BACKGROUND_SUBTRACTION = True)")
        add("")
        add(f"Per-image background levels subtracted (grey value, 0-{IMG_MAX_VALUE}):")
        # Group by condition for readability
        conditions_seen = []
        for key in bg_levels.keys():
            cond = key[0]
            if cond not in conditions_seen:
                conditions_seen.append(cond)
        for cond in conditions_seen:
            add(f"  {cond}")
            sessions_seen = []
            for key in bg_levels:
                if key[0] == cond and key[2] not in sessions_seen:
                    sessions_seen.append(key[2])
            for sess in sessions_seen:
                if len(sessions_seen) > 1:
                    add(f"    session '{sess}'")
                for key, bg in bg_levels.items():
                    if key[0] == cond and key[2] == sess:
                        indent = "      " if len(sessions_seen) > 1 else "    "
                        add(f"{indent}{key[1]:16}  bg = {bg:6.1f}")
    elif APPLY_BACKGROUND_SUBTRACTION:
        add("Enabled but no per-image levels were recorded "
            "(empty conditions_data?).")
    else:
        add("Disabled (APPLY_BACKGROUND_SUBTRACTION = False).")
        add("Threshold and metric values reflect raw pixel intensities.")
    add("")

    add("PER-LEAF METRICS COMPUTED")
    add(dash)
    add("Computed per (leaf, channel) and stored in fluorescence_results.csv.")
    add(f"Intensity mode: "
        f"{'THRESHOLD-RELATIVE (excess over low threshold)' if USE_THRESHOLD_RELATIVE_INTENSITY else 'ABSOLUTE grey value'}.")
    add("")
    add("  pct_cover             % of leaf pixels above the low threshold")
    add("  pct_cover_mid         % above the mid threshold")
    add("  pct_cover_high        % above the high threshold")
    if USE_THRESHOLD_RELATIVE_INTENSITY:
        add("  mean_fluor_intensity  mean of (px - low_threshold) for low-tier")
        add("                          pixels — i.e. mean EXCESS over threshold")
        add("  integrated_density    sum of (px - low_threshold) for low-tier pixels")
        add("  weighted_coverage     integrated_density")
        add(f"                          / (leaf_area * ({IMG_MAX_VALUE} - low_threshold)) * 100")
        add("                        Range 0-100. Control sits near 0 by design.")
    else:
        add("  mean_fluor_intensity  mean grey value of low-tier pixels")
        add("  integrated_density    sum of low-tier pixel intensities")
        add(f"  weighted_coverage     integrated_density / (leaf_area * {IMG_MAX_VALUE}) * 100")
    add("  p50_intensity         median grey value within leaf mask")
    add("  p75_intensity         75th percentile grey value within leaf mask")
    add("  p95_intensity         95th percentile grey value within leaf mask")
    add("")
    add("SIGNAL-CLUSTER NOISE FILTER")
    add(dash)
    if MIN_SIGNAL_CLUSTER_PX > 1:
        add(f"  MIN_SIGNAL_CLUSTER_PX = {MIN_SIGNAL_CLUSTER_PX}")
        add("    After applying each tier threshold, connected-component")
        add("    analysis (8-connectivity) is run on the resulting binary mask.")
        add("    Any cluster of above-threshold pixels smaller than this is")
        add("    dropped as noise speckle before computing % cover, mean")
        add("    intensity, integrated density and weighted coverage. Genuine")
        add("    biological signal spans multiple adjacent pixels; sensor")
        add("    read-noise and dust speckles are typically 1-3-pixel events.")
        add("    Filter is applied independently per tier (low/mid/high).")
    else:
        add("  Disabled (MIN_SIGNAL_CLUSTER_PX = 1) — every above-threshold")
        add("  pixel counts toward the metrics regardless of cluster size.")
    add("")

    add("STATISTICAL ANALYSIS")
    add(dash)
    add("  Omnibus test:           Kruskal-Wallis H per (channel, metric)")
    add("                          across conditions (non-parametric one-way)")
    add("  Post-hoc pairwise test: Mann-Whitney U, Holm-corrected (controls")
    add("                          family-wise error across pairwise comparisons)")
    add("  Why non-parametric:     per-leaf metrics are small-n, skewed, and")
    add("                          floor-bounded at zero in Control, violating")
    add("                          ANOVA normality / equal-variance assumptions.")
    add("                          With 2 conditions this is a single Mann-Whitney")
    add("                          U, matching compare_strains.py.")
    add("  Significance stars:     *   p<0.05")
    add("                          **  p<0.01")
    add("                          *** p<0.001")
    add("                          ****p<0.0001")
    add("                          ns  p>=0.05")
    add("")
    add(bar)

    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"      Parameters sheet -> {out_path}")


# ─── Background subtraction ───────────────────────────────────────────────────

def estimate_background(channel_img: np.ndarray,
                        leaf_union_mask: np.ndarray) -> float:
    """
    Estimate the per-image sensor / dark-noise floor as the median luminance
    of pixels OUTSIDE every leaf mask. Returns a single scalar grey-value.

    Median is used rather than mean because non-leaf regions occasionally
    contain bright specks (dust, debris, edge halos that escaped segmentation)
    that would skew a mean upward but barely move a median.
    """
    lum = to_luminance(channel_img)
    in_leaf = leaf_union_mask > 0
    non_leaf = lum[~in_leaf]
    if non_leaf.size == 0:
        return 0.0
    return float(np.median(non_leaf))


def subtract_background_uint8(channel_img: np.ndarray,
                              bg_level: float) -> np.ndarray:
    """
    Subtract a scalar background from a channel image (uint8 or uint16),
    clipping at 0 so we never produce negative values.  Preserves the input
    dtype (16-bit TIFFs stay 16-bit, 8-bit JPEGs stay 8-bit).

    Operates on the original 3-channel array element-wise (each channel gets
    the same scalar subtracted, which is fine because to_luminance() is
    monotone in each colour channel).
    """
    if bg_level <= 0:
        return channel_img
    max_value = get_image_max_value(channel_img)
    bg_int = int(round(bg_level))
    corrected = channel_img.astype(np.int32) - bg_int
    corrected = np.clip(corrected, 0, max_value).astype(channel_img.dtype)
    return corrected


# ─── Threshold derivation ─────────────────────────────────────────────────────

def select_control_leaves(control_leaves: list[dict],
                          control_channel_images: dict,
                          manual_selection: Optional[list[int]] = None,
                          outlier_mad: float = 0.0,
                          ) -> tuple[list[dict], list[dict], str]:
    """
    Decide which Control leaves contribute to threshold derivation.

    Returns (kept, rejected, reason_string), where:
      kept       — list of leaf dicts to use for threshold pooling
      rejected   — list of leaf dicts that were excluded
      reason     — short human-readable summary of how the selection was made

    Precedence:
      1. If manual_selection is provided (list of 1-based leaf numbers), use
         exactly those leaves; skip auto-rejection.
      2. Else if outlier_mad > 0, drop leaves whose per-leaf mean luminance
         (averaged across all channels) has |modified-z-score| > outlier_mad.
      3. Else keep all Control leaves.

    Each rejected leaf gets a `_rejection_reason` attribute attached for
    later reporting.
    """
    # ── 1. Manual selection takes precedence
    if manual_selection:
        wanted = set(int(n) for n in manual_selection)
        kept, rejected = [], []
        for lf in control_leaves:
            if lf.get("leaf_number") in wanted:
                kept.append(lf)
            else:
                lf["_rejection_reason"] = "not in --control-leaves"
                rejected.append(lf)
        reason = f"manual selection (--control-leaves {sorted(wanted)})"
        return kept, rejected, reason

    # ── 2. Auto MAD-based outlier rejection (needs ≥3 leaves to be meaningful)
    if outlier_mad and outlier_mad > 0 and len(control_leaves) >= 3:
        # Per-leaf mean luminance across all channels
        means = []
        for lf in control_leaves:
            in_leaf = lf["mask"] > 0
            ch_means = []
            for ch_img in control_channel_images.values():
                lum = to_luminance(ch_img)
                if int(np.sum(in_leaf)) > 0:
                    ch_means.append(float(np.mean(lum[in_leaf])))
            means.append(float(np.mean(ch_means)) if ch_means else 0.0)

        arr     = np.asarray(means, dtype=np.float64)
        median  = float(np.median(arr))
        mad     = float(np.median(np.abs(arr - median)))
        scale   = 1.4826 * mad  # MAD → SD-equivalent under Gaussian
        # If MAD is zero (all leaves identical), keep everything
        if scale == 0:
            return list(control_leaves), [], "auto (all leaves identical)"

        kept, rejected = [], []
        for i, lf in enumerate(control_leaves):
            z = abs(arr[i] - median) / scale
            if z > outlier_mad:
                lf["_rejection_reason"] = (
                    f"mean = {arr[i]:.1f}, cohort median = {median:.1f}, "
                    f"MAD-z = {z:.2f} > {outlier_mad}"
                )
                rejected.append(lf)
            else:
                kept.append(lf)

        reason = (f"automatic MAD outlier rejection "
                  f"(threshold = {outlier_mad} MADs, "
                  f"cohort median = {median:.1f}, scale = {scale:.2f})")
        return kept, rejected, reason

    # ── 3. Keep everything
    return list(control_leaves), [], "no filtering (all Control leaves used)"


def compute_control_thresholds(conditions_data: list,
                               control_name: str,
                               percentiles: tuple,
                               interior_erode_px: int = 0,
                               saturation_clip: Optional[int] = None,
                               control_leaves_override: Optional[list[dict]] = None,
                               ) -> dict:
    """
    Derive per-channel low/mid/high intensity tier thresholds from the
    distribution of in-leaf pixel intensities in the Control condition.

    Two cleanup steps make this robust against bright-edge artifacts that
    plagued naive percentile-of-leaf-pixels approaches:

      * `interior_erode_px` — erode the Control leaf masks before sampling
        pixels, so the bright trichome/halo edge zone (common in some plant
        lines) is excluded from the percentile calculation.
      * `saturation_clip` — exclude pixels at or above this luminance, so
        clipped/saturated pixels don't drag the high-tier threshold to 255.

    `control_leaves_override` lets the caller pass a pre-filtered list of
    Control leaves (e.g. after manual selection or automatic MAD-outlier
    rejection). When provided, ONLY those leaves are used for the pixel
    pool — the leaves found in conditions_data for the control condition
    are ignored.

    `saturation_clip` is in current-image-bit-depth units.  Pass None to
    disable saturation clipping; otherwise pixels at or above this value are
    excluded from the percentile pool.

    Returns {channel_name: (low_thresh, mid_thresh, high_thresh)} — empty
    dict if Control could not be located or yielded no leaves.
    """
    p_low, p_mid, p_high = percentiles
    channel_pixel_lists: dict[str, list] = {}
    # Default: disable saturation clipping (caller passes the bit-depth-aware
    # value).  The legacy default (255) only made sense for 8-bit images.
    if saturation_clip is None:
        saturation_clip = IMG_MAX_VALUE

    erode_kernel = None
    if interior_erode_px and interior_erode_px > 0:
        erode_kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (interior_erode_px, interior_erode_px)
        )

    for record in conditions_data:
        display_name, channel_images, channel_leaves = record[0], record[1], record[2]
        ref_channel = record[3] if len(record) > 3 else None
        if display_name != control_name:
            continue
        # Per-channel: derive each channel's threshold from ITS OWN control
        # leaves (masks are per-channel and not interchangeable across the
        # mis-aligned channels).
        for ch_name, ch_img in channel_images.items():
            if isinstance(channel_leaves, dict):
                leaves = channel_leaves.get(ch_name, [])
            else:
                leaves = channel_leaves
            # Outlier-rejection override applies to the reference channel only.
            if control_leaves_override is not None and ch_name == ref_channel:
                leaves = control_leaves_override
            if not leaves:
                continue
            union = None
            for lf in leaves:
                union = lf["mask"].copy() if union is None \
                    else cv2.bitwise_or(union, lf["mask"])
            if union is None:
                continue
            if erode_kernel is not None:
                interior = cv2.erode(union, erode_kernel)
                if int(np.sum(interior > 0)) > 0:
                    union = interior
            in_leaf = union > 0
            lum = to_luminance(ch_img)
            pixels = lum[in_leaf]
            ch_max = get_image_max_value(ch_img)
            if saturation_clip < ch_max:
                pixels = pixels[pixels < saturation_clip]
            channel_pixel_lists.setdefault(ch_name, []).append(pixels)

    thresholds = {}
    for ch_name, pixel_lists in channel_pixel_lists.items():
        all_pixels = np.concatenate(pixel_lists)
        if all_pixels.size == 0:
            continue
        low_t  = int(round(float(np.percentile(all_pixels, p_low))))
        mid_t  = int(round(float(np.percentile(all_pixels, p_mid))))
        high_t = int(round(float(np.percentile(all_pixels, p_high))))
        # Force strict monotonicity in case percentiles collapse on a flat
        # distribution (e.g. a near-uniformly dim channel).
        mid_t  = max(mid_t,  low_t + 1)
        high_t = max(high_t, mid_t + 1)
        thresholds[ch_name] = (low_t, mid_t, high_t)

    return thresholds


# ─── Statistical comparisons ──────────────────────────────────────────────────

def p_to_stars(p: float) -> str:
    """Convert a p-value to the conventional significance-star annotation."""
    if p < 0.0001: return "****"
    if p < 0.001:  return "***"
    if p < 0.01:   return "**"
    if p < 0.05:   return "*"
    return "ns"


def _holm_correct(pvals: list[float]) -> list[float]:
    """Holm–Bonferroni step-down correction for a family of raw p-values.

    Returns adjusted p-values in the SAME order as the input. Holm controls
    the family-wise error rate exactly like Bonferroni but is uniformly more
    powerful (it spends the α budget progressively rather than dividing it
    flat). For a single comparison it returns the raw p unchanged — so the
    2-condition case here matches an uncorrected Mann–Whitney U.
    """
    m = len(pvals)
    if m <= 1:
        return [min(max(p, 0.0), 1.0) for p in pvals]
    order = sorted(range(m), key=lambda k: pvals[k])  # ascending raw p
    adj = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvals[idx])
        adj[idx] = min(running, 1.0)
    return adj


def pairwise_stats(df: pd.DataFrame,
                   conditions: list[str],
                   channel: str,
                   metric: str,
                   column: Optional[str] = None) -> list[dict]:
    """
    Kruskal–Wallis (omnibus) + Mann–Whitney U pairwise post-hoc, Holm-corrected,
    comparing each condition for a given (channel, metric). Returns a list of
    dicts (one per pair).

    By default the dataframe column is built as f"{channel}__{metric}" (the
    standard per-channel pattern). For columns that don't fit that pattern
    (e.g. a metric whose column name spans two channels), pass `column`
    directly — `channel` and `metric` are then used only as labels in the
    output rows.

    Non-parametric tests are used (rather than ANOVA + Tukey HSD) because the
    per-leaf fluorescence metrics are small-n, skewed, and floor-bounded at
    zero in Control — conditions that violate ANOVA's normality / equal-variance
    assumptions. Kruskal–Wallis and Mann–Whitney U operate on ranks and make no
    such assumptions, and Holm controls the family-wise error rate across the
    pairwise comparisons within each (channel, metric). With exactly two
    conditions this reduces to a single uncorrected Mann–Whitney U, matching
    compare_strains.py so the per-strain and cross-strain stars agree.
    """
    col = column if column is not None else f"{channel}__{metric}"
    if col not in df.columns:
        return []

    groups, group_names = [], []
    for cond in conditions:
        vals = df[df["condition"] == cond][col].dropna().values
        if len(vals) >= 2:
            groups.append(vals)
            group_names.append(cond)
    if len(groups) < 2:
        return []

    # Omnibus: Kruskal–Wallis H-test (non-parametric one-way). Guard the
    # degenerate all-identical case, which raises inside scipy.
    try:
        h_stat, omni_p = scistats.kruskal(*groups)
        h_stat, omni_p = float(h_stat), float(omni_p)
    except ValueError:
        h_stat, omni_p = float("nan"), 1.0

    pair_idxs = list(combinations(range(len(groups)), 2))

    # Raw pairwise Mann–Whitney U p-values, then Holm-adjust as one family.
    raw_p = []
    for i, j in pair_idxs:
        try:
            _, p_raw = scistats.mannwhitneyu(
                groups[i], groups[j], alternative="two-sided"
            )
            p_raw = float(p_raw)
        except ValueError:        # e.g. both groups identical
            p_raw = 1.0
        raw_p.append(p_raw)
    adj_p = _holm_correct(raw_p)

    out = []
    for (i, j), p_raw, p in zip(pair_idxs, raw_p, adj_p):
        out.append({
            "channel":       channel,
            "metric":        metric,
            "condition_a":   group_names[i],
            "condition_b":   group_names[j],
            "n_a":           int(len(groups[i])),
            "n_b":           int(len(groups[j])),
            "mean_a":        round(float(np.mean(groups[i])), 3),
            "mean_b":        round(float(np.mean(groups[j])), 3),
            "test":          "Mann–Whitney U (Holm)",
            "omnibus_test":  "Kruskal–Wallis",
            "omnibus_H":     round(h_stat, 3) if h_stat == h_stat else float("nan"),
            "omnibus_p":     float(f"{omni_p:.5g}"),
            "post_hoc_p_raw": float(f"{p_raw:.5g}"),
            "post_hoc_p":    float(f"{p:.5g}"),
            "significance":  p_to_stars(p),
        })
    return out


# ─── Visualisation: plots ─────────────────────────────────────────────────────

# Shared caption describing the statistics, mirrored on every condition-comparison
# figure so the stars are self-documenting (matches compare_strains.py). The test
# name adapts to the number of conditions: with 2 groups the stars are a single
# Mann–Whitney U (the Kruskal–Wallis omnibus / Holm correction are no-ops), so
# naming the full framework would overstate it; with 3+ groups the omnibus +
# correction genuinely apply.
def stats_caption(n_conditions: int) -> str:
    if n_conditions <= 2:
        test = "Mann–Whitney U"
    else:
        test = "Kruskal–Wallis + Mann–Whitney U (Holm-corrected)"
    return (
        "Bars = mean ± SD · points = individual leaves.   "
        f"Significance: {test} — "
        "ns · * p<0.05 · ** p<0.01 · *** p<0.001 · **** p<1e-4"
    )


def _nice_axis_max(value: float) -> float:
    """Round a data maximum up to a clean axis bound (1, 2, 2.5, 5 × 10ⁿ …).

    Keeps the y-axis tight to the data instead of pegging every percentage panel
    at 100, while still landing on round, readable numbers.
    """
    if value <= 0 or not np.isfinite(value):
        return 1.0
    exp = math.floor(math.log10(value))
    base = 10.0 ** exp
    for mult in (1, 1.2, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if base * mult >= value - 1e-12:
            return round(base * mult, 6)
    return base * 10


def _metric_data_max(df: pd.DataFrame,
                     channels: list[str],
                     conditions: list[str],
                     metric: str,
                     column_for: Optional[dict] = None) -> float:
    """Largest value a panel for `metric` must show across all channels —
    the bigger of each group's (mean + SD) and its single largest leaf — so the
    shared axis never clips an error bar or scatter point."""
    m = 0.0
    for ch in channels:
        col = (column_for or {}).get(ch) or f"{ch}__{metric}"
        if col not in df.columns:
            continue
        for cond in conditions:
            sub = df[df["condition"] == cond][col].dropna()
            if sub.empty:
                continue
            sd = float(sub.std()) if len(sub) > 1 else 0.0
            m = max(m, float(sub.max()), float(sub.mean()) + sd)
    return m


def _render_metric_panel(ax,
                         df: pd.DataFrame,
                         conditions: list[str],
                         channel: str,
                         metric: str,
                         ylabel: str,
                         title_suffix: str,
                         ymax: float,
                         column: Optional[str] = None,
                         ymin: float = 0.0) -> None:
    """
    Render one bar+scatter+errorbar+significance-bracket panel onto `ax`.

    ymax / ymin define the data range; the frame extends above ymax to leave
    room for significance brackets. Pass `column` directly for metrics whose
    column name doesn't fit the channel__metric pattern.
    """
    col = column if column is not None else f"{channel}__{metric}"
    if col not in df.columns:
        ax.set_visible(False)
        return

    cond_colors = get_condition_colors(len(conditions))
    n_cond = len(conditions)
    x_ticks, x_labels = [], []
    rng = np.random.default_rng(42)

    for xi, cond in enumerate(conditions):
        sub = df[df["condition"] == cond][col].dropna()
        if sub.empty:
            continue
        color = cond_colors[xi]
        mu, sd = sub.mean(), sub.std()

        ax.bar(xi, mu, width=0.55, color=color, alpha=0.35,
               zorder=2, edgecolor=color, linewidth=1.2)
        ax.errorbar(xi, mu, yerr=sd, fmt="none",
                    color="black", capsize=6, capthick=1.5,
                    linewidth=1.5, zorder=4)
        jitter = rng.uniform(-0.12, 0.12, len(sub))
        ax.scatter(xi + jitter, sub.values,
                   color=color, s=55, alpha=0.85,
                   edgecolors="white", linewidths=0.5, zorder=5)

        x_ticks.append(xi)
        x_labels.append(cond.replace("_", "\n"))

    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, fontsize=9)
    ax.set_title(f"{channel} — {title_suffix}", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_xlim(-0.6, n_cond - 0.4)

    span = ymax - ymin

    # ── Compute brackets FIRST so we can size the y-axis to actually fit them.
    # For datasets with many conditions the ns-bracket stack swamps the bars
    # (21 brackets at N=7), so when N ≥ SIGNIFICANCE_HIDE_NS_THRESHOLD we drop
    # ns comparisons and keep only the significant ones.
    all_results = pairwise_stats(df, conditions, channel, metric, column=column)
    hide_ns = len(conditions) >= SIGNIFICANCE_HIDE_NS_THRESHOLD
    if all_results and hide_ns:
        all_results = [r for r in all_results if r["significance"] != "ns"]
    if all_results:
        all_results.sort(
            key=lambda r: abs(conditions.index(r["condition_a"])
                              - conditions.index(r["condition_b"]))
        )

    # Bracket geometry — vertical "drop" arms tall enough to clearly link each
    # bracket to the bars it spans, and a per-bracket step large enough that
    # the stars stay separable.
    bracket_h     = span * 0.03   # height of the vertical arms of each [ ]
    inter_step    = span * 0.07   # vertical distance between bracket levels
    base_pad      = span * 0.04   # gap between top of data and lowest bracket
    n_brackets    = len(all_results) if all_results else 0

    # Reserve enough headroom: padding + N brackets + a little extra above the
    # topmost stars so they don't collide with the panel title.
    if n_brackets > 0:
        headroom = base_pad + n_brackets * inter_step + span * 0.04
    else:
        headroom = span * 0.05

    ax.set_ylim(ymin, ymax + headroom)

    # Tick selection: nice round ticks spanning the DATA range only (the bracket
    # headroom above ymax is left tick-free). MaxNLocator adapts to whatever the
    # data-driven ymax is — %, 0–1 ratios, or 16-bit intensities alike — so a
    # panel whose data tops out at ~30 % is no longer stuck on a 0–100 axis.
    if ymax <= 1.2 and ymin >= -1.2:
        ax.set_yticks([t for t in (-1.0, -0.5, 0.0, 0.5, 1.0) if ymin <= t <= ymax])
    else:
        locator = matplotlib.ticker.MaxNLocator(nbins=6, steps=[1, 2, 2.5, 5, 10])
        ticks = [t for t in locator.tick_values(ymin, ymax)
                 if ymin - 1e-9 <= t <= ymax + 1e-9]
        if ticks:
            ax.set_yticks(ticks)

    if ymin < 0:
        ax.axhline(0, color="black", linewidth=0.7, alpha=0.5, zorder=1)

    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    # Draw the brackets and their stars
    if all_results:
        for idx, r in enumerate(all_results):
            i = conditions.index(r["condition_a"])
            j = conditions.index(r["condition_b"])
            # Top of this bracket level (the horizontal connector sits here);
            # the vertical drop arms extend `bracket_h` below it.
            y_top = ymax + base_pad + idx * inter_step + bracket_h
            y_arm_base = y_top - bracket_h
            ax.plot([i, i, j, j],
                    [y_arm_base, y_top, y_top, y_arm_base],
                    color="black", linewidth=1.0,
                    solid_capstyle="butt", zorder=6)
            is_ns = r["significance"] == "ns"
            ax.text(
                (i + j) / 2, y_top + span * 0.005,
                r["significance"],
                ha="center", va="bottom",
                fontsize=9 if is_ns else 11,
                fontweight="normal" if is_ns else "bold",
                fontstyle="italic" if is_ns else "normal",
                color="#555" if is_ns else "black",
            )


def _save_metric_grid(df: pd.DataFrame,
                      conditions: list[str],
                      metrics_spec: list[tuple],
                      out_path: str,
                      suptitle: str,
                      fig_width: float) -> None:
    """
    Generic plot grid: channels × metrics. `metrics_spec` is a list of
    (metric, ylabel, title_suffix, ymax) tuples.
    """
    channels = order_channels(list(dict.fromkeys(
        c.split("__")[0] for c in df.columns if "__" in c)))
    n_ch = len(channels)
    n_metrics = len(metrics_spec)
    fig, axes = plt.subplots(n_ch, n_metrics,
                             figsize=(fig_width, 4.5 * n_ch),
                             squeeze=False)
    fig.suptitle(suptitle, fontsize=14, y=1.03)
    fig.text(0.5, 1.005, stats_caption(len(conditions)), ha="center", va="bottom",
             fontsize=9, color="#444")

    # Per-panel autoscale: each (channel, metric) panel is scaled to its own data
    # (rounded to a clean bound), so a channel that only reaches ~30 % isn't stuck
    # on a 0–100 axis. The rounding keeps the look consistent across panels.
    for row_idx, ch in enumerate(channels):
        for col_idx, (metric, ylabel, title_suffix, ymax) in enumerate(metrics_spec):
            dmax = _metric_data_max(df, [ch], conditions, metric)
            ymax_use = _nice_axis_max(dmax) if dmax > 0 else ymax
            _render_metric_panel(axes[row_idx][col_idx], df, conditions,
                                 ch, metric, ylabel, title_suffix, ymax_use)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plots saved → {out_path}")


def save_plots(df: pd.DataFrame,
               conditions: list[str],
               out_path: str) -> None:
    """% cover + weighted coverage per channel."""
    metrics_spec = [
        ("pct_cover",         "% leaf area",         "% Fluorescence Cover", 100),
        ("weighted_coverage", "weighted coverage (%)",
         "Weighted Coverage\n(integrates area × intensity)", 100),
    ]
    _save_metric_grid(df, conditions, metrics_spec, out_path,
                      "Fluorescence per channel by condition", fig_width=12)


def save_intensity_plots(df: pd.DataFrame,
                         conditions: list[str],
                         channel_thresholds: dict,
                         percentiles: tuple,
                         out_path: str) -> None:
    """
    Intensity-profile plot: low / mid / high tier cover + 95th-percentile
    intensity per channel. Panel titles show the channel-specific tier
    thresholds derived from Control's pixel-intensity distribution.
    """
    channels = order_channels(list(dict.fromkeys(
        c.split("__")[0] for c in df.columns if "__" in c)))
    n_ch = len(channels)
    n_metrics = 4
    fig, axes = plt.subplots(n_ch, n_metrics,
                             figsize=(22, 4.5 * n_ch),
                             squeeze=False)
    p_low, p_mid, p_high = percentiles
    fig.suptitle(
        "Intensity-profile analysis per channel — thresholds from Control "
        f"pixel distribution ({p_low:g}th / {p_mid:g}th / {p_high:g}th percentile)",
        fontsize=13, y=1.03,
    )
    fig.text(0.5, 1.005, stats_caption(len(conditions)), ha="center", va="bottom",
             fontsize=9, color="#444")

    fallback_scaled = (scale_8bit_threshold(FALLBACK_FLUOR_THRESHOLDS[0]),
                       scale_8bit_threshold(FALLBACK_FLUOR_THRESHOLDS[1]),
                       scale_8bit_threshold(FALLBACK_FLUOR_THRESHOLDS[2]))
    for row_idx, ch in enumerate(channels):
        low_t, mid_t, high_t = channel_thresholds.get(ch, fallback_scaled)
        metrics_spec = [
            ("pct_cover",      "% leaf area",
             f"Low signal cover (>{low_t})",  100),
            ("pct_cover_mid",  "% leaf area",
             f"Mid signal cover (>{mid_t})",  100),
            ("pct_cover_high", "% leaf area",
             f"High signal cover (>{high_t})", 100),
            ("p95_intensity",  f"intensity (0–{IMG_MAX_VALUE})",
             "95th-percentile intensity (peak signal)", IMG_MAX_VALUE),
        ]
        # Per-panel autoscale: each (channel, metric) panel fits its own data.
        for col_idx, (metric, ylabel, title_suffix, ymax) in enumerate(metrics_spec):
            dmax = _metric_data_max(df, [ch], conditions, metric)
            ymax_use = _nice_axis_max(dmax) if dmax > 0 else ymax
            _render_metric_panel(axes[row_idx][col_idx], df, conditions,
                                 ch, metric, ylabel, title_suffix, ymax_use)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Plots saved → {out_path}")


# ─── Composite-image overlay ─────────────────────────────────────────────────

# ─── File discovery ───────────────────────────────────────────────────────────

def session_stem(filename: str, channel_patterns: dict) -> Optional[str]:
    """
    Return the acquisition stem of a channel filename — everything before the
    "(<channel>)" marker — or None if the file names no known channel.

    "DZA 12.8 OS(SYPRO Ruby).raw16 copy 2.tif"  →  "DZA 12.8 OS"
    "ctrl 29.7(DyLight 488).raw16.tif"          →  "ctrl 29.7"

    The stem identifies the imaging SESSION: every channel exported from one
    capture shares it, and a re-shoot on another day (or at another exposure)
    gets a different one. Note the trailing "copy 2" is *after* the marker, so
    Finder-duplicated files still group with their session.
    """
    if not filename.lower().endswith(IMAGE_EXTENSIONS):
        return None
    lower = filename.lower()
    for pattern in channel_patterns.values():
        idx = lower.find(f"({pattern.lower()})")
        if idx > 0:
            stem = filename[:idx].strip()
            if stem:
                return stem
    return None


def normalise_session_key(stem: str, *condition_labels: str) -> str:
    """
    Strip a leading condition name from an acquisition stem, so that the same
    capture is identified identically under every condition.

    Exports are inconsistent about this. One session may name each condition's
    file separately ("ctrl 29.7", "n116 29.7", "ps01 29.7") while another uses
    one name for the whole tray ("DZA 12.8 OS"). Left raw, the first session
    would look like three different sessions — each holding a single condition
    and therefore no control to derive thresholds from. Trimming the condition
    token collapses those three back to one shared session ("29.7").
    """
    s = stem.strip()
    for label in condition_labels:
        if not label:
            continue
        if s.lower().startswith(label.lower()):
            trimmed = s[len(label):].strip(" _-")
            if trimmed:
                return trimmed
    return s


def find_channel_image_sets(condition_dir: str,
                            channel_patterns: dict,
                            name_prefix: Optional[str] = None,
                            ) -> "dict[str, dict[str, str]]":
    """
    Group one condition's images into complete imaging SESSIONS.

    Returns {session_stem: {channel_short: path}} preserving discovery order.

    A condition folder may hold more than one capture of the same plants — a
    repeat shoot on a later date, or the same tray at a second exposure. The
    old single-image lookup returned whichever file os.listdir yielded first,
    so extra sessions were silently ignored and, worse, the three "channels"
    could be assembled from different captures. Grouping by stem makes every
    session explicit; the caller decides whether to pool them as replicates.

    Only sessions carrying EVERY detected channel are returned, so a stray
    single-channel export cannot masquerade as a replicate. If NO stem is
    complete, the export split one capture across several stems (the ChemiDoc
    does this — "OS 26.5 2(SYPRO Ruby)" alongside "OS 26.5 4(DyLight 488)"),
    so the channels are assembled across stems into a single unnamed session.
    That is the original behaviour, and it is only reached when per-stem
    grouping cannot work at all.
    """
    if not os.path.isdir(condition_dir):
        return {}

    prefix_lower = name_prefix.lower() if name_prefix else None
    try:
        files = sorted(os.listdir(condition_dir))
    except OSError:
        return {}

    # stem -> channel -> path, filling TIFFs first so a 16-bit file always wins
    # over an 8-bit JPEG export of the same capture.
    sets: "dict[str, dict[str, str]]" = {}
    for ext_group in ((".tif", ".tiff"), (".jpg", ".jpeg")):
        for filename in files:
            fname_lower = filename.lower()
            if not fname_lower.endswith(ext_group):
                continue
            if prefix_lower and not fname_lower.startswith(prefix_lower):
                continue
            stem = session_stem(filename, channel_patterns)
            if stem is None:
                continue
            for short, pattern in channel_patterns.items():
                if pattern.lower() in fname_lower:
                    sets.setdefault(stem, {}).setdefault(
                        short, os.path.join(condition_dir, filename))
                    break

    n_channels = len(channel_patterns)
    complete = {stem: chans for stem, chans in sets.items()
                if len(chans) == n_channels}
    if complete:
        return complete

    # Assemble across stems, keeping the first match per channel in the same
    # TIFF-before-JPEG, name-sorted order used above.
    merged: "dict[str, str]" = {}
    for chans in sets.values():
        for ch, path in chans.items():
            merged.setdefault(ch, path)
    return {"": merged} if merged else {}


# ─── Dataset selection ────────────────────────────────────────────────────────

CONTROL_NAME_ALIASES = ("control", "ctrl", "wt", "wildtype", "wild-type",
                        "healthy", "uninfested", "uninfected", "mock", "none")

# File extensions auto-detection will look for. Kept in sync with
# find_channel_image — TIFF is preferred for quantitative analysis (lossless,
# 16-bit depth from Bio-Rad ChemiDoc), JPEG retained for backward compatibility
# with older 8-bit datasets.
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".tif", ".tiff")

# Subfolder names that are NEVER conditions, even though they may contain files
# matching a channel pattern. e.g. a "jpgs" export dump sits alongside the real
# per-condition TIFFs and would otherwise be picked up as a spurious condition.
NON_CONDITION_FOLDER_NAMES = (
    "jpgs", "jpg", "jpeg", "jpegs", "png", "pngs", "tifs", "tif", "tiffs",
    "composite", "composites", "chlorophyll images", "chlorophyll",
    "fluorescence_results", "results", "output", "outputs",
    "raw", "notes", "archive", "old", "backup", "__pycache__",
)

# Plant strains (Medicago lines) recognised in dataset/filename auto-detection.
# These are PLANT genotypes; aphid strains like N116 or PS01 are NOT plant
# strains and must not appear here, otherwise they'd be mis-identified as the
# plant background in any dataset where aphid type appears in filenames.
PLANT_STRAINS = ("A17", "DZA", "RNIL", "SNIL")


def detect_strain(base_dir: str, condition_folders: dict) -> str:
    """
    Detect plant strain from the base directory name (most reliable source —
    typically named "<plate> <strain>"). If the base dir doesn't disclose a
    strain, fall back to scanning image filenames — but only accept a strain
    that appears CONSISTENTLY across every condition folder. This guards
    against false positives from condition-specific tokens (e.g. an aphid
    type that happens to share a name with a plant line, like the N116 aphid
    appearing only in the N116-aphid condition folder).

    Returns "" if no strain is unambiguously identified.
    """
    # 1. Base directory name (case-insensitive)
    base_name = os.path.basename(base_dir.rstrip(os.sep)).upper()
    for strain in PLANT_STRAINS:
        # Word-style match first to avoid e.g. "SNIL" matching "TRANSGENIC".
        tokens = base_name.replace("_", " ").replace("-", " ").split()
        if strain in tokens:
            return strain
    for strain in PLANT_STRAINS:
        if strain in base_name:
            return strain

    # 2. Filename consistency: a strain must appear in EVERY condition folder
    # (≥1 image filename) before we accept it as the plant strain. This
    # excludes condition-specific tokens (aphid types, plate IDs, etc.).
    folder_strains: list[set[str]] = []
    for folder_name in condition_folders.keys():
        folder_path = os.path.join(base_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        try:
            files = os.listdir(folder_path)
        except OSError:
            continue
        found_in_folder: set[str] = set()
        for fname in files:
            if not fname.lower().endswith(IMAGE_EXTENSIONS):
                continue
            up = fname.upper()
            for strain in PLANT_STRAINS:
                if strain in up:
                    found_in_folder.add(strain)
        folder_strains.append(found_in_folder)

    if folder_strains:
        # Strains present in every condition folder
        consistent = set.intersection(*folder_strains) if folder_strains else set()
        if consistent:
            # Prefer the declared order in PLANT_STRAINS so the result is stable
            for strain in PLANT_STRAINS:
                if strain in consistent:
                    return strain
    return ""


def parse_exclusion_spec(spec: str) -> dict:
    """
    Parse a leaf-exclusion string into {condition: [leaf_numbers]}.

    Accepts, in any mixture:
        "infested:6"            "Infested:6, Control:3,4"
        "ctrl:3 5; ps01:2"      "n116:1,2 ps01:4"
    Condition names are matched case-insensitively against the run's condition
    display names by the caller. Shared by --exclude-leaves and the interactive
    prompt so both understand exactly the same syntax.
    """
    out: dict = {}
    if not spec:
        return out
    import re as _re
    for m in _re.finditer(r"([^:;,]+?)\s*:\s*([\d ,]+)", spec):
        cond = m.group(1).strip()
        nums = [int(t) for t in m.group(2).replace(",", " ").split()
                if t.strip().isdigit()]
        if cond and nums:
            out.setdefault(cond, [])
            out[cond] += nums
    return out


def save_leaf_qc_image(leaves: list[dict],
                       channel_images: dict,
                       output_dir: str,
                       condition: str,
                       title: str = "") -> str:
    """
    Save a numbered map of the detected leaves for one condition.

    Written for EVERY condition (not just Control) so the leaf numbers used by
    --exclude-leaves can be read off directly, and so a headless run still
    leaves behind something to check the segmentation against.
    """
    composite = make_detection_composite(channel_images)
    vis_bgr = cv2.cvtColor(composite, cv2.COLOR_RGB2BGR)
    for lf in leaves:
        n = lf.get("leaf_number", "?")
        cx, cy = lf["centroid"]
        cv2.drawContours(vis_bgr, [lf["contour"]], -1, (0, 220, 0), 3)
        for colour, thick in (((0, 0, 0), 4), ((0, 220, 0), 2)):
            cv2.putText(vis_bgr, f"L{n}", (int(cx) - 20, int(cy) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, thick,
                        cv2.LINE_AA)

    os.makedirs(output_dir, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in condition)
    path = os.path.join(output_dir, f"_leaf_qc_{safe}.png")
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.imshow(cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title or f"{condition} — detected leaves (L1…Ln)", fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _open_in_viewer(path: str) -> None:
    """Best-effort open of an image in the OS viewer; silent if unavailable."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif sys.platform.startswith("linux"):
            subprocess.Popen(["xdg-open", path])
        elif sys.platform == "win32":
            os.startfile(path)  # type: ignore[attr-defined]
    except Exception:
        pass


def _prompt_leaf_exclusions(qc_paths: dict,
                            leaf_numbers: dict) -> dict:
    """
    Interactive prompt to drop anomalous leaves from ANY condition.

    Excluded leaves are removed from every channel and every downstream step —
    background estimation, threshold derivation, metrics, overlays and stats —
    so a leaf that segmented badly (merged, clipped by the frame edge, or moved
    between exposures) can be taken out of the analysis entirely.

    Returns {condition: [leaf_numbers]}; empty dict to keep everything.
    Only called on a live terminal and only when --exclude-leaves was not given.
    """
    print(f"\n  ┌─ Remove anomalous leaves (any condition) "
          f"{'─' * 24}")
    for cond, nums in leaf_numbers.items():
        print(f"  │  {cond:14} leaves {nums}")
        maps = qc_paths.get(cond) or ["?"]
        for i, p in enumerate(maps):
            print(f"  │  {'':14} {'map →' if i == 0 else '     '} {p}")
    print(f"  │")
    print(f"  │  Enter leaves to EXCLUDE as  <condition>:<numbers>, e.g.")
    example = list(leaf_numbers)[0] if leaf_numbers else "control"
    print(f"  │      {example}:3,5")
    if len(leaf_numbers) > 1:
        second = list(leaf_numbers)[1]
        print(f"  │      {example}:3,5  {second}:2")
    print(f"  │  — or press Enter to keep every leaf —")
    print(f"  └{'─' * 66}")

    try:
        raw = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  (no input — keeping every leaf)")
        return {}
    if not raw:
        print("  Keeping every leaf.")
        return {}

    parsed = parse_exclusion_spec(raw)
    # Map whatever the user typed onto the real condition names, case-insensitively.
    resolved: dict = {}
    for cond, nums in parsed.items():
        match = next((c for c in leaf_numbers if c.lower() == cond.lower()), None)
        if match is None:
            match = next((c for c in leaf_numbers
                          if cond.lower() in c.lower()), None)
        if match is None:
            print(f"  ⚠  Unknown condition '{cond}' — ignored "
                  f"(expected one of: {', '.join(leaf_numbers)})")
            continue
        valid = [n for n in nums if n in leaf_numbers[match]]
        missing = sorted(set(nums) - set(valid))
        if missing:
            print(f"  ⚠  {match}: no leaf numbered {missing} — ignored")
        if valid:
            resolved.setdefault(match, [])
            resolved[match] += valid
    if resolved:
        print(f"  Excluding: "
              f"{', '.join(f'{c} L{sorted(set(v))}' for c, v in resolved.items())}")
    return resolved


def _prompt_control_leaf_selection(
    control_leaves: list[dict],
    control_channel_images: dict,
    output_dir: str,
) -> Optional[list[int]]:
    """
    Interactive terminal prompt that lets the user choose which Control leaves
    to use for threshold derivation.

    Saves a quick QC image (``_control_leaf_qc.png``) labelled with leaf
    numbers, tries to open it in the system viewer, then waits for input.

    Returns
    -------
    list[int] | None
        A list of 1-based leaf numbers to keep, or *None* to let the
        automatic MAD-based outlier rejection decide.

    Notes
    -----
    Only called when stdin is a live terminal AND ``--control-leaves`` was
    not supplied on the command line.  Batch / headless runs are not
    affected.
    """
    qc_path = save_leaf_qc_image(
        control_leaves, control_channel_images, output_dir,
        f"{CONTROL_CONDITION_NAME}_thresholds",
        title="Control leaves — choose which to use for threshold derivation\n"
              "(close this window or leave it open, then answer in the terminal)",
    )
    _open_in_viewer(qc_path)

    # ── Prompt ────────────────────────────────────────────────────────────
    leaf_nums = sorted(lf.get("leaf_number") for lf in control_leaves)
    print(f"\n  ┌─ Control leaf selection ─────────────────────────────────────────")
    print(f"  │  QC image → {qc_path}")
    print(f"  │  Control leaves detected: {leaf_nums}")
    print(f"  │")
    print(f"  │  Enter a comma-separated list of leaf numbers to use for")
    print(f"  │  threshold derivation  (e.g.  1,3,5,7)")
    print(f"  │  — or press Enter to use automatic MAD-based selection —")
    print(f"  └──────────────────────────────────────────────────────────────────")

    try:
        raw = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n      (interrupted — using automatic selection)")
        return None

    if not raw:
        print("      → automatic MAD-based selection will be used.")
        return None

    try:
        requested = [int(n.strip()) for n in raw.split(",") if n.strip()]
    except ValueError:
        print(f"      ⚠  Could not parse '{raw}' — using automatic selection.")
        return None

    valid   = [n for n in requested if n in leaf_nums]
    invalid = [n for n in requested if n not in leaf_nums]
    if invalid:
        print(f"      ⚠  Leaf number(s) {invalid} not found in Control — ignoring.")
    if not valid:
        print("      ⚠  No valid leaf numbers given — using automatic selection.")
        return None

    print(f"      → Using control leaves: {sorted(valid)}")
    return sorted(valid)


def open_folder_picker(title: str = "Select folder",
                       initialdir: Optional[str] = None) -> str:
    """
    Open a tkinter folder-selection dialog. Returns the chosen path or "".
    Falls back gracefully (returning "") if tkinter is unavailable
    (e.g. headless server).
    """
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except tk.TclError:
            pass
        path = filedialog.askdirectory(
            title=title,
            initialdir=initialdir or os.getcwd(),
        )
        root.destroy()
        return path or ""
    except Exception as e:
        print(f"  ⚠  GUI folder picker unavailable: {e}")
        return ""


def _detect_image_subfolders(base_dir: str,
                             channel_patterns: dict) -> list[str]:
    """
    List immediate subfolders of base_dir that hold images — either directly
    (a condition folder) or one level down (a strain folder whose conditions
    are themselves subfolders). This filters out unrelated subfolders such as
    raw-TIFF dumps or notes.

    Looking one level deeper matters for mixed parents: a dataset can hold one
    strain as loose prefixed files and another as condition subfolders, and
    without the deeper look the second strain is silently dropped.
    """
    found = []
    has_tiff = {}
    for entry in sorted(os.listdir(base_dir)):
        full = os.path.join(base_dir, entry)
        if not os.path.isdir(full):
            continue
        # Skip export dumps / results folders that merely happen to contain
        # channel-named files (e.g. a "jpgs" folder next to the real TIFFs).
        if entry.lower() in NON_CONDITION_FOLDER_NAMES:
            continue
        try:
            files = os.listdir(full)
        except OSError:
            continue
        # Require at least one file matching any channel pattern
        matching = [
            f for f in files
            for pattern in channel_patterns.values()
            if pattern.lower() in f.lower() and f.lower().endswith(IMAGE_EXTENSIONS)
        ]
        if matching:
            found.append(entry)
            has_tiff[entry] = any(f.lower().endswith((".tif", ".tiff"))
                                  for f in matching)
            continue
        # No loose images — accept it if a child folder holds some, which makes
        # this a strain folder containing per-condition subfolders.
        if _has_condition_subfolders(full, channel_patterns):
            found.append(entry)
            has_tiff[entry] = True

    # If SOME candidates hold TIFFs and others only JPEGs, the JPEG-only ones are
    # almost certainly export dumps rather than conditions — drop them. (A wholly
    # JPEG dataset is untouched: the filter only fires on a mix.)
    if any(has_tiff.values()) and not all(has_tiff.values()):
        found = [e for e in found if has_tiff[e]]
    return found


def _has_condition_subfolders(folder: str, channel_patterns: dict,
                              minimum: int = 2) -> bool:
    """True if `folder` holds at least `minimum` child folders containing images."""
    n = 0
    try:
        entries = sorted(os.listdir(folder))
    except OSError:
        return False
    for entry in entries:
        full = os.path.join(folder, entry)
        if not os.path.isdir(full) or entry.lower() in NON_CONDITION_FOLDER_NAMES:
            continue
        try:
            files = os.listdir(full)
        except OSError:
            continue
        if any(pattern.lower() in f.lower()
               and f.lower().endswith(IMAGE_EXTENSIONS)
               for f in files for pattern in channel_patterns.values()):
            n += 1
            if n >= minimum:
                return True
    return False


def _looks_like_condition_name(name: str) -> bool:
    """True if a folder name reads as a treatment condition rather than a genotype."""
    lower = name.lower()
    return any(alias in lower for alias in CONTROL_NAME_ALIASES)


def _detect_filename_conditions(folder: str,
                                channel_patterns: dict) -> dict[str, str]:
    """
    FLAT-layout condition discovery: find conditions encoded in FILENAMES rather
    than subfolders.

    Bio-Rad exports one file per (condition, channel) into a single folder, named
    "<condition><common suffix>(<channel>).<ext>", e.g.
        ctrl 29.7(SYPRO Ruby).raw16.tif
        n116 29.7(SYPRO Ruby).raw16.tif
        ps01 29.7(SYPRO Ruby).raw16.tif
    Everything before the "(" is the condition stem. Returns
    {display_label: filename_prefix}, e.g. {"ctrl": "ctrl 29.7", ...}.

    A stem only qualifies if it has a file for EVERY detected channel, so a stray
    single-channel export can't masquerade as a condition. Returns {} when the
    folder holds no such files (i.e. it's a normal subfolder-per-condition set).
    """
    try:
        files = sorted(os.listdir(folder))
    except OSError:
        return {}

    # stem -> set of channels present
    stems: dict[str, set] = {}
    for f in files:
        if not f.lower().endswith(IMAGE_EXTENSIONS):
            continue
        for short, pattern in channel_patterns.items():
            marker = f"({pattern})".lower()
            idx = f.lower().find(marker)
            if idx <= 0:
                continue
            stem = f[:idx].strip()
            if stem:
                stems.setdefault(stem, set()).add(short)
            break

    if not stems:
        return {}
    # Keep only stems carrying the full channel set.
    n_channels = len(channel_patterns)
    complete = {s: chs for s, chs in stems.items() if len(chs) == n_channels}
    if not complete:
        return {}

    # Tidy the display label by stripping the acquisition suffix shared by every
    # stem (e.g. the "29.7" in "ctrl 29.7"), which carries no condition meaning.
    stem_list = sorted(complete)
    token_lists = [s.split() for s in stem_list]
    while (len(token_lists[0]) > 1
           and all(len(t) > 1 for t in token_lists)
           and len({t[-1] for t in token_lists}) == 1):
        token_lists = [t[:-1] for t in token_lists]
    labels = [" ".join(t) for t in token_lists]

    out: dict[str, str] = {}
    for label, stem in zip(labels, stem_list):
        # Guard against two stems tidying down to the same label.
        if label in out:
            label = stem
        out[label] = stem
    return out


def _identify_control(condition_folders: list[str],
                      override: Optional[str] = None) -> str:
    """
    Pick the most likely control folder. If `override` is provided, use it
    (case-insensitive match). Otherwise look for any folder whose name
    contains one of CONTROL_NAME_ALIASES. Falls back to the first folder.
    """
    if override:
        for c in condition_folders:
            if c.lower() == override.lower():
                return c
        print(f"  ⚠  --control '{override}' not found in {condition_folders}; "
              "falling back to auto-detection.")
    for c in condition_folders:
        name = c.lower()
        if any(alias in name for alias in CONTROL_NAME_ALIASES):
            return c
    print(f"  ⚠  No folder name matches a control alias "
          f"({', '.join(CONTROL_NAME_ALIASES)}); using first folder "
          f"'{condition_folders[0]}' as control.")
    return condition_folders[0]


def _detect_channels(condition_dir: str,
                     channel_patterns: dict) -> dict:
    """Filter CHANNEL_PATTERNS to only those whose pattern matches a file here."""
    try:
        files = os.listdir(condition_dir)
    except OSError:
        return {}
    found: dict[str, str] = {}
    for short, pattern in channel_patterns.items():
        for f in files:
            if (pattern.lower() in f.lower()
                    and f.lower().endswith(IMAGE_EXTENSIONS)):
                found[short] = pattern
                break
    return found


def configure_run(base_dir_override: Optional[str] = None) -> dict:
    """
    Resolve the dataset to analyse and all derived configuration. Order of
    precedence for the base dir:
      1. --base-dir command-line argument
      2. tkinter folder-picker dialog
      3. The hardcoded BASE_DIR constant (last-resort fallback)

    Returns a dict with keys: base_dir, output_dir, condition_folders,
    control_name, channel_patterns.
    """
    parser = argparse.ArgumentParser(
        description="Autofluorescence Analyser 2.0 — leaf segmentation, "
                    "tiered fluorescence metrics, and pairwise stats.",
    )
    parser.add_argument("--base-dir", help="Dataset folder (skips GUI picker).")
    parser.add_argument("--output-dir",
                        help="Output folder (default: <base-dir>/fluorescence_results).")
    parser.add_argument("--control",
                        help="Folder name to use as control (case-insensitive).")
    parser.add_argument("--control-leaves",
                        help="Comma-separated 1-based leaf numbers from the "
                             "Control condition to use for threshold derivation "
                             "(e.g. '1,3,5,7'). Skips automatic outlier "
                             "rejection. Leaf numbers correspond to the L1, L2, "
                             "... labels in the overlay images, which are "
                             "assigned in row-major reading order.")
    parser.add_argument("--sessions",
                        help="Only analyse imaging sessions whose name contains "
                             "one of these (comma-separated), e.g. "
                             "--sessions 29.7. Use to restrict a multi-session "
                             "dataset to one exposure so its absolute grey "
                             "values stay comparable with another strain "
                             "imaged in that same session.")
    parser.add_argument("--thresholds", choices=("auto", "fixed", "control"),
                        default="auto",
                        help="Intensity-tier cutoffs. 'fixed' uses the "
                             "calibrated FIXED_CHANNEL_THRESHOLDS; 'control' "
                             "derives them from control-leaf percentiles. "
                             "'auto' (default) follows the script's "
                             "USE_FIXED_THRESHOLDS setting. One set of cutoffs "
                             "is always applied across every imaging session.")
    parser.add_argument("--no-gui", action="store_true",
                        help="Don't open the folder picker — require --base-dir.")
    parser.add_argument("--exclude-leaves",
                        help="Manually drop leaves (all channels), e.g. "
                             "'Infested:6, Control:3,4'. Condition names match the "
                             "folder display names; leaf numbers are the L1, L2… "
                             "labels in the overlays. Use for leaves that moved "
                             "between channel exposures / are clearly wrong.")
    args, _ = parser.parse_known_args()

    # Parse the manual leaf-exclusion spec into {condition: [leaf_numbers]}.
    # Accepted: "Infested:6, Control:3 4" or "Infested:6,7; Control:3".
    # Conditions are separated by ';'. Within a condition the numbers may be
    # separated by spaces or commas, so we split conditions on ';' first, then
    # on any "Name:nums" segment.
    manual_excluded_cli = parse_exclusion_spec(args.exclude_leaves or "")
    if manual_excluded_cli:
        print(f"  Manual leaf exclusions: {manual_excluded_cli}")

    # ── 1. Base directory. `base_dir_override` is used when main() has detected
    # a parent-of-strains folder and is re-entering once per strain.
    base_dir = base_dir_override or args.base_dir
    if not base_dir and not args.no_gui:
        print("\nOpening folder picker… (select the dataset folder containing "
              "your condition subfolders)")
        base_dir = open_folder_picker(
            title="Select dataset folder (containing condition subfolders)",
        )
    if not base_dir:
        if os.path.isdir(BASE_DIR):
            print(f"  ⓘ  No folder chosen — falling back to hardcoded BASE_DIR = "
                  f"'{BASE_DIR}'.")
            base_dir = BASE_DIR
        else:
            raise SystemExit(
                "No dataset folder selected. Pass --base-dir or pick a folder "
                "from the GUI."
            )

    if not os.path.isdir(base_dir):
        raise SystemExit(f"Base directory not found: {base_dir}")
    print(f"\nDataset:  {base_dir}")

    # ── 2. Discover conditions. Two supported layouts:
    #   (a) subfolder-per-condition:  <base>/control/…  <base>/infested/…
    #   (b) FLAT, condition in filename: <base>/ctrl 29.7(SYPRO Ruby).tif …
    def _flat_conditions_in(folder: str) -> dict:
        chans = _detect_channels(folder, CHANNEL_PATTERNS)
        if not chans:
            return {}
        return _detect_filename_conditions(folder, chans)

    subfolders = _detect_image_subfolders(base_dir, CHANNEL_PATTERNS)

    # Guard: if EVERY image subfolder itself holds a full set of filename-encoded
    # conditions, those subfolders are STRAINS, not conditions. Analysing them as
    # conditions silently compares genotypes and (worse) takes each channel from
    # whichever condition os.listdir happened to yield first.
    if subfolders:
        # A folder set that includes a CONTROL is a set of conditions, whatever
        # its filenames look like. This is what stops a condition folder holding
        # two imaging sessions ("ctrl 29.7…" + "DZA 12.8…") being mistaken for a
        # genotype — which would compare a re-shoot against the original as
        # though the date were a treatment.
        control_named = [s for s in subfolders if _looks_like_condition_name(s)]
        strain_like = [
            s for s in subfolders
            if len(_flat_conditions_in(os.path.join(base_dir, s))) >= 2
            or _has_condition_subfolders(os.path.join(base_dir, s),
                                         CHANNEL_PATTERNS)
        ]
        if (not control_named
                and strain_like and len(strain_like) == len(subfolders)):
            # Analysing these as conditions would compare genotypes instead of
            # treatments, so hand them back to main() to run one strain at a
            # time (each writing its own <strain>/fluorescence_results).
            print(f"  ⓘ  {len(subfolders)} strain folder(s) detected "
                  f"({', '.join(subfolders)}), each with its own conditions in "
                  f"the filenames.\n      Analysing each strain separately so "
                  f"conditions aren't confused with genotypes.")
            return {
                "strain_dirs": [os.path.join(base_dir, s) for s in subfolders],
                "parent_dir":  base_dir,
            }

    condition_prefixes: dict[str, str] = {}
    if subfolders:
        # ── (a) Subfolder-per-condition
        control_name = _identify_control(subfolders, override=args.control)
        # Reorder so the control comes first — keeps plots and printouts in a
        # consistent Control → treatments orientation.
        ordered = [control_name] + [s for s in subfolders if s != control_name]
        condition_folders = {sf: sf for sf in ordered}
        # Detect channels from the CONTROL folder so we aren't tripped up by a
        # treatment folder with a partial channel set.
        ref_dir = os.path.join(base_dir, control_name)
        channel_patterns = _detect_channels(ref_dir, CHANNEL_PATTERNS)
    else:
        # ── (b) Flat layout — conditions come from filename prefixes
        channel_patterns = _detect_channels(base_dir, CHANNEL_PATTERNS)
        flat = (_detect_filename_conditions(base_dir, channel_patterns)
                if channel_patterns else {})
        if not flat:
            raise SystemExit(
                f"No conditions found in {base_dir}. Expected either "
                f"subfolders per condition, or files named "
                f"'<condition>(<channel>).<ext>' for channel patterns "
                f"{list(CHANNEL_PATTERNS.keys())}."
            )
        control_name = _identify_control(list(flat), override=args.control)
        ordered = [control_name] + [c for c in flat if c != control_name]
        condition_folders = {c: c for c in ordered}
        condition_prefixes = {c: flat[c] for c in ordered}
        ref_dir = base_dir
        print(f"  ⓘ  Flat layout — conditions read from filename prefixes: "
              f"{', '.join(f'{k} → {v!r}' for k, v in condition_prefixes.items())}")

    if not channel_patterns:
        raise SystemExit(
            f"No images matching channel patterns "
            f"{list(CHANNEL_PATTERNS.keys())} found in {ref_dir}. "
            "Edit CHANNEL_PATTERNS at the top of the script to match your "
            "filename convention."
        )

    # ── 4. Output directory: per-dataset by default
    output_dir = args.output_dir or os.path.join(base_dir, "fluorescence_results")

    # ── 5. Detect plant strain (A17 / N116 / RNIL / SNIL) for overlay titles
    strain = detect_strain(base_dir, condition_folders)

    # ── 6. Summarise what we'll do
    print(f"Output:   {output_dir}")
    print(f"Strain:   {strain or '(none detected — overlay titles will omit strain)'}")
    print(f"Conditions detected ({len(condition_folders)}):")
    for folder in condition_folders:
        marker = "  ← control" if folder == control_name else ""
        if "+" in folder:
            marker += "  (mixed)"
        print(f"    • {folder}{marker}")
    mixed_conditions = [c for c in condition_folders if "+" in c]
    if mixed_conditions:
        print(f"    ⓘ {len(mixed_conditions)} mixed-treatment condition(s) "
              f"detected (folder names contain '+')")
    print(f"Channels detected ({len(channel_patterns)}):")
    for short, pattern in channel_patterns.items():
        print(f"    • {short}  (pattern: '{pattern}')")
    print("")

    # Parse --control-leaves into a list of ints (or None if not given)
    control_leaves_manual: Optional[list[int]] = None
    if args.control_leaves:
        try:
            control_leaves_manual = [
                int(n.strip()) for n in args.control_leaves.split(",") if n.strip()
            ]
            print(f"Control leaves (manual override): {control_leaves_manual}")
        except ValueError:
            print(f"  ⚠  Could not parse --control-leaves '{args.control_leaves}', "
                  "ignoring (will use auto-rejection or all leaves).")
            control_leaves_manual = None

    return {
        "base_dir":              base_dir,
        "output_dir":            output_dir,
        "condition_folders":     condition_folders,
        "condition_prefixes":    condition_prefixes,
        "control_name":          control_name,
        "channel_patterns":      channel_patterns,
        "strain":                strain,
        "control_leaves_manual": control_leaves_manual,
        "manual_excluded_cli":   manual_excluded_cli,
        "thresholds_mode":       args.thresholds,
        "session_filter":        [s.strip().lower()
                                  for s in (args.sessions or "").split(",")
                                  if s.strip()],
    }


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    """Entry point. Resolves the dataset, then runs the analysis — once, or
    once per strain when a parent-of-strains folder was selected."""
    cfg = configure_run()

    strain_dirs = cfg.get("strain_dirs")
    if not strain_dirs:
        return run_analysis(cfg)

    # Parent-of-strains: analyse each strain in turn. Each run writes its own
    # <strain>/fluorescence_results, matching how the 26.5 dataset is handled.
    for i, sdir in enumerate(strain_dirs, 1):
        print("\n" + "=" * 78)
        print(f"  STRAIN {i}/{len(strain_dirs)}:  {os.path.basename(sdir)}")
        print("=" * 78)
        try:
            run_analysis(configure_run(base_dir_override=sdir))
        except SystemExit as e:
            print(f"  ⚠  Skipped {os.path.basename(sdir)}: {e}")
        except Exception as e:
            print(f"  ⚠  Failed on {os.path.basename(sdir)}: "
                  f"{type(e).__name__}: {e}")

    parent = cfg.get("parent_dir", "")
    print("\n" + "=" * 78)
    print(f"  All {len(strain_dirs)} strain(s) analysed. Compare them with:")
    print(f'      python3 compare_strains.py --parent "{parent}"')
    print("=" * 78)
    return None


def run_analysis(cfg: dict):
    # Apply the resolved configuration to the module-level globals so the rest
    # of the pipeline picks up this run's choices without any further wiring.
    global BASE_DIR, OUTPUT_DIR, CONDITION_FOLDERS, CHANNEL_PATTERNS, \
        CONTROL_CONDITION_NAME
    BASE_DIR              = cfg["base_dir"]
    OUTPUT_DIR            = cfg["output_dir"]
    CONDITION_FOLDERS     = cfg["condition_folders"]
    CHANNEL_PATTERNS      = cfg["channel_patterns"]
    CONTROL_CONDITION_NAME = cfg["control_name"]
    condition_prefixes     = cfg.get("condition_prefixes") or {}
    strain                 = cfg["strain"]
    control_leaves_manual  = cfg.get("control_leaves_manual")
    manual_excluded_cli    = cfg.get("manual_excluded_cli") or {}
    thresholds_mode        = cfg.get("thresholds_mode", "auto")
    session_filter         = cfg.get("session_filter") or []

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Remove stale overlay PNGs from previous runs so the output dir reflects
    # the current run only. Cover the old fixed-prefix names AND the new
    # strain-prefix names (which include "" for no-strain runs).
    import glob
    for stale in glob.glob(os.path.join(OUTPUT_DIR, "fluorescence_overlay_*.png")):
        os.remove(stale)
    for stale in glob.glob(os.path.join(OUTPUT_DIR, "overlay_*.png")):
        os.remove(stale)
    for stale in glob.glob(os.path.join(OUTPUT_DIR, "composite_overlay_*.png")):
        os.remove(stale)
    # Leaf QC maps are rewritten per run; drop any left over from a previous
    # run whose condition set was different (including the pre-2026 name).
    for stale in glob.glob(os.path.join(OUTPUT_DIR, "_leaf_qc_*.png")):
        os.remove(stale)
    stale_qc = os.path.join(OUTPUT_DIR, "_control_leaf_qc.png")
    if os.path.isfile(stale_qc):
        os.remove(stale_qc)
    # Build list of conditions and their folders
    conditions_list = list(CONDITION_FOLDERS.values())
    condition_folder_map = {v: k for k, v in CONDITION_FOLDERS.items()}
    
    # ─── PHASE 1 ───────────────────────────────────────────────────────────
    # Discover images and segment leaves. Defer analysis until thresholds
    # are derived from the Control distribution (PHASE 3).
    print(f"\n[1/7] Discovering channel images in: {BASE_DIR}/")
    conditions_data: list = []  # (display, channel_images, leaves, ref_ch, session)
    registration_flags: dict = {}  # display_name -> {channel: (ncc, scale)} low-confidence
    misregistration_flags: dict = {}  # display_name -> [(leaf_number, [channels])]

    # Build the work list: one item per (condition × imaging session). A
    # condition photographed more than once contributes several sessions, whose
    # leaves are POOLED as independent replicates — n is leaves, not images.
    work_items: list = []          # (display_name, session_key, {channel: path})
    sessions_per_condition: dict = {}
    for folder_name, display_name in CONDITION_FOLDERS.items():
        # Subfolder-per-condition layout uses <base>/<folder>; the flat layout
        # keeps every condition in <base> and distinguishes them by a filename
        # prefix, so the images must be filtered by that prefix instead.
        file_prefix = condition_prefixes.get(folder_name)
        condition_dir = (BASE_DIR if file_prefix
                         else os.path.join(BASE_DIR, folder_name))
        where = f"{file_prefix}*" if file_prefix else f"{folder_name}/"
        sets = find_channel_image_sets(condition_dir, CHANNEL_PATTERNS,
                                       name_prefix=file_prefix)
        if not sets:
            print(f"\n  → {display_name} ({where})")
            print(f"      ⚠  No complete channel set found for {display_name}")
            continue
        # Rename each session by what identifies the CAPTURE rather than the
        # condition, so one tray shot across three folders is one session.
        # Skipped if it would make two of this condition's sessions collide.
        renamed = {normalise_session_key(stem, folder_name, display_name): paths
                   for stem, paths in sets.items()}
        if len(renamed) == len(sets):
            sets = renamed
        if session_filter:
            sets = {k: v for k, v in sets.items()
                    if any(f in k.lower() for f in session_filter)}
            if not sets:
                print(f"\n  → {display_name} ({where})")
                print(f"      ⚠  No session matching --sessions "
                      f"{session_filter} for {display_name}")
                continue
        sessions_per_condition[display_name] = list(sets)
        note = ("" if len(sets) == 1
                else f"  — {len(sets)} imaging sessions, pooled as replicates")
        print(f"\n  → {display_name} ({where}){note}")
        for stem, paths in sets.items():
            work_items.append((display_name, stem, paths))

    if not work_items:
        print("\n  ✗ No complete channel sets found. Check BASE_DIR and filenames.")
        return

    multi_session = any(len(v) > 1 for v in sessions_per_condition.values())
    if multi_session:
        # How the sessions are actually reconciled depends on the threshold
        # mode, which is not resolved until PHASE 3 — so say nothing about it
        # here beyond the fact that pooling is happening.
        print(f"\n      ⓘ  Replicate sessions detected — their leaves are pooled "
              f"(n = leaves, not images).")

    # Leaf numbers must stay unique within a condition (they key --exclude-leaves
    # and the QC maps), so each session's leaves continue where the last stopped.
    leaf_offsets: dict = {}

    for display_name, session_key, session_paths in work_items:
        if len(sessions_per_condition.get(display_name, [])) > 1:
            print(f"\n    ▸ session '{session_key}'")

        condition_channel_images = {}
        for channel_short in CHANNEL_PATTERNS:
            img_path = session_paths.get(channel_short)
            if img_path and os.path.isfile(img_path):
                try:
                    img = load_image_rgb(img_path)
                    condition_channel_images[channel_short] = img
                    print(f"      ✓ {channel_short:15} → {os.path.basename(img_path)}")
                except Exception as e:
                    print(f"      ✗ {channel_short:15} → Error loading: {e}")
            else:
                print(f"      ✗ {channel_short:15} → Not found")

        if not condition_channel_images:
            print(f"      ⚠  No images found for {display_name}")
            continue

        # ── Channel registration ──────────────────────────────────────────
        # Align every channel to the reference frame so the channels pixel-
        # overlay (they are exported at different crops). After this one leaf
        # mask set lines up with every channel.
        reg_info: dict[str, tuple] = {}
        if REGISTER_CHANNELS and len(condition_channel_images) > 1:
            ref_for_reg = (PER_CHANNEL_REFERENCE
                           if PER_CHANNEL_REFERENCE in condition_channel_images
                           else next(iter(condition_channel_images)))
            print(f"      Registering channels to {ref_for_reg} "
                  f"(scale+translation)…")
            condition_channel_images, reg_info = register_channels(
                condition_channel_images, ref_for_reg
            )
            for ch_name, (ncc, scale) in reg_info.items():
                flag = "" if ncc >= REGISTER_MIN_NCC else "  ⚠ LOW CONFIDENCE"
                print(f"        {ch_name:15} ncc={ncc:.2f} scale={scale:.2f}{flag}")
            low_conf = [c for c, (n, _) in reg_info.items() if n < REGISTER_MIN_NCC]
            if low_conf:
                registration_flags[display_name] = {
                    c: reg_info[c] for c in low_conf
                }

        if PER_CHANNEL_ANALYSIS:
            # ── Per-channel detection ──────────────────────────────────────
            # Detect leaves independently in each channel's OWN frame so masks
            # and overlays line up with that channel. The channel TIFFs are
            # cropped/scaled differently and do not pixel-overlay, so a shared
            # composite mask would not match any single channel.
            print(f"      Segmenting leaves per channel "
                  f"(area: {MIN_LEAF_AREA_PX}–{MAX_LEAF_AREA_PX} px²)…")
            channel_leaves: dict[str, list[dict]] = {}
            for ch_name, ch_img in condition_channel_images.items():
                lvs = detect_leaves_in_channel(
                    ch_img, MIN_LEAF_AREA_PX, MAX_LEAF_AREA_PX
                )
                channel_leaves[ch_name] = lvs
                print(f"        {ch_name:15} → {len(lvs)} leaf(s)")

            # Reference channel defines canonical numbering; fall back to the
            # channel with the most detections if the preferred one is absent.
            ref_channel = (
                PER_CHANNEL_REFERENCE
                if channel_leaves.get(PER_CHANNEL_REFERENCE)
                else max(channel_leaves, key=lambda c: len(channel_leaves[c]),
                         default=None)
            )
            if not ref_channel or not channel_leaves.get(ref_channel):
                print(f"      ⚠  No leaves detected in any channel for {display_name}")
                continue

            number_leaves_against_reference(channel_leaves, ref_channel)
            offset = leaf_offsets.get(display_name, 0)
            for ch_name, lvs in channel_leaves.items():
                for lf in lvs:
                    lf["condition"] = display_name
                    lf["session"] = session_key
                    lf["leaf_number"] = lf.get("leaf_number", 0) + offset
                lvs.sort(key=lambda l: l["leaf_number"])
            n_ref = len(channel_leaves[ref_channel])
            highest = max((lf["leaf_number"] for lf in channel_leaves[ref_channel]),
                          default=offset)
            leaf_offsets[display_name] = highest
            numbering = f", numbered L{offset + 1}–L{highest}" if offset else ""
            print(f"      Reference channel: {ref_channel} "
                  f"({n_ref} leaves{numbering})")
            conditions_data.append(
                (display_name, condition_channel_images, channel_leaves,
                 ref_channel, session_key)
            )
            continue

        # ── Legacy shared-composite path (PER_CHANNEL_ANALYSIS = False) ─────
        # Build the detection composite from the reference + only the channels
        # that registered well. A badly-registered channel (low ncc) would
        # smear mis-placed tissue into the composite and corrupt segmentation
        # (merging/splitting/hiding real leaves), so it's excluded from
        # detection — it's still measured per-leaf afterwards.
        if AUTO_DISQUALIFY_MISREGISTERED:
            detect_channels = {ref_for_reg: condition_channel_images[ref_for_reg]} \
                if ref_for_reg in condition_channel_images else {}
            for ch_name, img in condition_channel_images.items():
                if ch_name == ref_for_reg:
                    continue
                ncc = reg_info.get(ch_name, (1.0, 1.0))[0]
                if ncc >= REGISTER_MIN_NCC:
                    detect_channels[ch_name] = img
            if not detect_channels:
                detect_channels = condition_channel_images
            excluded_from_detect = [c for c in condition_channel_images
                                    if c not in detect_channels]
            if excluded_from_detect:
                print(f"      Detection composite excludes poorly-registered "
                      f"channel(s): {', '.join(excluded_from_detect)}")
        else:
            # Manual-disqualification mode: use every channel for detection.
            detect_channels = condition_channel_images
        composite_img = make_detection_composite(detect_channels)
        print(f"      Segmenting leaves (area: {MIN_LEAF_AREA_PX}–{MAX_LEAF_AREA_PX} px²)…")
        leaves = segment_leaves(composite_img, MIN_LEAF_AREA_PX, MAX_LEAF_AREA_PX)
        print(f"      Found {len(leaves)} leaf candidate(s)")
        if len(leaves) == 0:
            print(f"      ⚠  No leaves detected in {display_name}")
            continue
        offset = leaf_offsets.get(display_name, 0)
        for i, lf in enumerate(leaves):
            lf["condition"] = display_name
            lf["session"] = session_key
            lf["leaf_number"] = offset + i + 1
        leaf_offsets[display_name] = offset + len(leaves)
        # Reference channel = registration target (leaves live in its frame).
        ref_channel = (PER_CHANNEL_REFERENCE
                       if PER_CHANNEL_REFERENCE in condition_channel_images
                       else next(iter(condition_channel_images)))

        # Per-leaf local mask refinement — snap each leaf's mask precisely onto
        # its leaf in every channel (corrects residual offset + small movement).
        if REFINE_LEAF_REGISTRATION and len(condition_channel_images) > 1:
            refine_leaf_masks_per_channel(
                leaves, condition_channel_images, ref_channel,
                reg_info=reg_info,
                min_area=MIN_LEAF_AREA_PX, max_area=MAX_LEAF_AREA_PX)
            snapped = [(lf["leaf_number"], sorted(lf["misreg_channels"]))
                       for lf in leaves if lf.get("misreg_channels")]
            if snapped:
                print(f"      ⚠  Could not place leaf in channel (no counterpart) "
                      f"— flagged:")
                for n, chs in snapped:
                    print(f"          L{n}: {', '.join(chs)}")
                    misregistration_flags.setdefault(display_name, []).append(
                        (n, chs))

        # Optional stricter centroid-offset QC that DROPS mis-registered
        # leaf×channel measurements entirely (off by default; refinement above
        # already snaps recoverable leaves).
        if AUTO_EXCLUDE_MISREGISTERED and len(condition_channel_images) > 1:
            flag_misregistered_leaves(leaves, condition_channel_images, ref_channel)
            flagged = [(lf["leaf_number"], sorted(lf["misreg_channels"]))
                       for lf in leaves if lf.get("misreg_channels")]
            if flagged:
                print(f"      ⚠  Mis-registered leaf×channel (excluded from those "
                      f"channels):")
                for n, chs in flagged:
                    print(f"          L{n}: {', '.join(chs)}")
                    misregistration_flags.setdefault(display_name, []).append(
                        (n, chs))

        # Manual full-leaf exclusion (user-specified, all channels). The script
        # config is resolved for THIS strain + condition; the --exclude-leaves
        # flag is already scoped to this run's strain so it's keyed by condition.
        manual_drop = set(_manual_exclusions_for(
            [strain, os.path.basename(BASE_DIR.rstrip(os.sep))], display_name))
        if manual_excluded_cli:
            manual_drop |= set(manual_excluded_cli.get(display_name, []))
        if manual_drop:
            kept = [lf for lf in leaves if lf["leaf_number"] not in manual_drop]
            dropped = sorted(lf["leaf_number"] for lf in leaves
                             if lf["leaf_number"] in manual_drop)
            print(f"      ⚠  Manually excluded leaves (all channels): "
                  f"{dropped}")
            leaves = kept

        if not leaves:
            print(f"      ⚠  All leaves excluded for {display_name}")
            continue

        # Same leaf set applies to every (registered) channel.
        channel_leaves = {ch: leaves for ch in condition_channel_images}
        conditions_data.append(
            (display_name, condition_channel_images, channel_leaves,
             ref_channel, session_key)
        )

    if not conditions_data:
        print("\n  ✗ No images or leaves detected. Check BASE_DIR and folder names.")
        return

    # ─── LEAF QC MAPS + INTERACTIVE EXCLUSION (every condition) ────────────
    # A numbered leaf map is written for EVERY condition so the numbers used by
    # --exclude-leaves can be read straight off the image. On a live terminal
    # (and only when --exclude-leaves was not supplied) the user is then offered
    # the chance to drop anomalous leaves from ANY condition — merged blobs,
    # leaves clipped by the frame edge, or ones that moved between exposures.
    # Doing this BEFORE background subtraction means an excluded leaf is absent
    # from every downstream step: background, thresholds, metrics and stats.
    qc_paths, leaf_numbers = {}, {}
    for display_name, channel_images, channel_leaves, ref_channel, session_key \
            in conditions_data:
        lvs = channel_leaves[ref_channel]
        # One map per (condition × session) — numbers continue across sessions,
        # so a leaf number still identifies exactly one leaf in the condition.
        multi = len(sessions_per_condition.get(display_name, [])) > 1
        label = f"{display_name} [{session_key}]" if multi else display_name
        qc_paths.setdefault(display_name, []).append(save_leaf_qc_image(
            lvs, {ref_channel: channel_images[ref_channel]},
            OUTPUT_DIR, label,
            title=f"{label} — detected leaves "
                  f"(exclude with --exclude-leaves \"{display_name}:N\")"))
        leaf_numbers.setdefault(display_name, [])
        leaf_numbers[display_name] += [lf["leaf_number"] for lf in lvs]
    for cond in leaf_numbers:
        leaf_numbers[cond] = sorted(leaf_numbers[cond])
    print(f"      Leaf QC maps → {OUTPUT_DIR}/_leaf_qc_<condition>.png")

    if not manual_excluded_cli and sys.stdin.isatty():
        for paths in qc_paths.values():
            for p in paths:
                _open_in_viewer(p)
        drops = _prompt_leaf_exclusions(qc_paths, leaf_numbers)
        if drops:
            trimmed = []
            for display_name, channel_images, channel_leaves, ref_channel, \
                    session_key in conditions_data:
                dn = set(drops.get(display_name, []))
                if not dn:
                    trimmed.append((display_name, channel_images,
                                    channel_leaves, ref_channel, session_key))
                    continue
                new_leaves = {
                    ch: [lf for lf in lvs if lf["leaf_number"] not in dn]
                    for ch, lvs in channel_leaves.items()
                }
                if not new_leaves.get(ref_channel):
                    print(f"      ⚠  Every leaf excluded for {display_name} "
                          f"[{session_key}] — that session dropped.")
                    continue
                trimmed.append((display_name, channel_images,
                                new_leaves, ref_channel, session_key))
            conditions_data = trimmed
            if not conditions_data:
                print("\n  ✗ All conditions were excluded — nothing to analyse.")
                return

    # ─── PHASE 2 ───────────────────────────────────────────────────────────
    # Per-image background subtraction (the sensor / dark-noise floor).
    # Computed from non-leaf pixels (using the union of leaf masks for that
    # image) and subtracted from the channel image in place. After this,
    # every downstream step (threshold derivation, metrics, overlays) sees
    # background-corrected images, so percentiles reflect signal above noise.
    bg_levels: dict = {}  # (display_name, ch_name) -> bg level
    if APPLY_BACKGROUND_SUBTRACTION:
        print(f"\n[2/7] Subtracting per-image background "
              f"(median of non-leaf pixels)…")
        corrected_data = []
        for record in conditions_data:
            display_name, channel_images, channel_leaves = record[0], record[1], record[2]
            ref_channel = record[3]
            corrected_channels = {}
            for ch_name, ch_img in channel_images.items():
                # Background from THIS channel's own leaf union (per-channel
                # masks; channels are not aligned).
                union = None
                for lf in channel_leaves.get(ch_name, []):
                    m = leaf_mask_for_channel(lf, ch_name)
                    union = m.copy() if union is None \
                        else cv2.bitwise_or(union, m)
                if union is None:
                    corrected_channels[ch_name] = ch_img
                    continue
                bg = estimate_background(ch_img, union)
                corrected_channels[ch_name] = subtract_background_uint8(ch_img, bg)
                # Background is per IMAGE, so a condition imaged twice has one
                # level per session — key it by session to keep both.
                bg_levels[(display_name, ch_name, record[4])] = bg
                print(f"      {display_name:14}  {ch_name:14}  bg = {bg:6.1f}")
            corrected_data.append(
                (display_name, corrected_channels, channel_leaves, ref_channel,
                 record[4])
            )
        conditions_data = corrected_data
    else:
        print(f"\n[2/7] Background subtraction disabled "
              f"(APPLY_BACKGROUND_SUBTRACTION = False) — skipping.")

    # Thresholds are derived ONCE for the whole run, across every session.
    #
    # Deliberately NOT per session. Repeat captures here use identical
    # acquisition settings — the number in a filename is the DATE (29.7 = 29
    # July, 12.8 = 12 August), not an exposure time — so grey values from
    # different sessions are already on a common scale. If one batch of plants
    # is dimmer on average, that is a real biological difference between
    # batches, and re-zeroing each session against its own control would
    # subtract exactly the signal being measured. Neither imaging date is a
    # privileged reference.
    _sessions_seen: dict = {}
    for rec in conditions_data:
        _sessions_seen.setdefault(rec[0], set()).add(rec[4])
    replicated = any(len(v) > 1 for v in _sessions_seen.values())

    session_keys = [""]

    def _group_of(rec):
        return ""

    # ─── INTERACTIVE CONTROL-LEAF SELECTION ───────────────────────────────
    # If --control-leaves was not given on the command line AND we are
    # running in a live terminal, pause here so the user can inspect the
    # segmentation and pick which Control leaves to use.  Headless / piped
    # runs are not affected (sys.stdin.isatty() is False in those cases).
    # Skipped for multi-session runs: each session derives its own thresholds
    # from its own control, so one prompt could not answer for all of them —
    # automatic MAD-outlier rejection handles them instead.
    if control_leaves_manual is None and sys.stdin.isatty():
        for rec in conditions_data:
            if rec[0] == CONTROL_CONDITION_NAME:
                ref_ch = rec[3]
                control_leaves_manual = _prompt_control_leaf_selection(
                    control_leaves=rec[2][ref_ch],
                    control_channel_images={ref_ch: rec[1][ref_ch]},
                    output_dir=OUTPUT_DIR,
                )
                break


    # ─── PHASE 3 ───────────────────────────────────────────────────────────
    # Either (a) read the per-channel low/mid/high cutoffs straight from
    # FIXED_CHANNEL_THRESHOLDS, or (b) derive them at runtime from
    # percentiles of the Control pixel pool. Mode is set by
    # USE_FIXED_THRESHOLDS at the top of the script.
    #
    print(f"\n[3/7] Selecting Control leaves and deriving per-channel thresholds…")

    # FIXED_CHANNEL_THRESHOLDS and the *_MAX caps in the USER CONFIGURATION
    # block are calibrated in 8-bit grey values (0–255).  If the loaded
    # images are 16-bit (e.g. TIFFs from the Bio-Rad ChemiDoc), scale them
    # up to the matching 16-bit value (× 257) so the same fractional cutoff
    # is applied regardless of bit depth.
    def _scaled_triplet(t8: tuple) -> tuple:
        return (scale_8bit_threshold(t8[0]),
                scale_8bit_threshold(t8[1]),
                scale_8bit_threshold(t8[2]))

    fallback_scaled = _scaled_triplet(FALLBACK_FLUOR_THRESHOLDS)
    if IMG_BIT_DEPTH != 8:
        print(f"      Bit depth: {IMG_BIT_DEPTH}-bit (max grey value "
              f"{IMG_MAX_VALUE})")
        print(f"      8-bit-calibrated thresholds will be auto-scaled by "
              f"×{IMG_MAX_VALUE/255:.0f}")

    # Fixed cutoffs are absolute grey values, so they are only meaningful while
    # every image shares an exposure. Across sessions they systematically
    # under-report the shorter exposure — in testing a control condition read
    # 17% coverage at one exposure and 3% at another. Control-derived cutoffs
    # re-zero each session against its own control, so force them when pooling
    # unless the user explicitly asked for fixed.
    use_fixed = USE_FIXED_THRESHOLDS
    if thresholds_mode == "fixed":
        use_fixed = True
    elif thresholds_mode == "control":
        use_fixed = False
    if replicated:
        print(f"      ⓘ  {len(_sessions_seen)} condition(s) span several imaging "
              f"sessions. One set of\n         cutoffs is applied to all of "
              f"them, so a batch that is genuinely dimmer\n         stays "
              f"dimmer in the results rather than being normalised away.")

    def _derive_session_thresholds(records: list) -> tuple:
        """Thresholds + control-leaf provenance for the run."""
        caps_applied: dict[str, tuple] = {}
        control_record = next(
            (r for r in records if r[0] == CONTROL_CONDITION_NAME), None)

        leaves_used: list[dict] = []
        selection: dict = {
            "reason":   "(no Control condition found)",
            "kept":     [],
            "rejected": [],
        }
        if control_record is not None:
            # Control-leaf selection uses the REFERENCE channel's leaves (and
            # that channel's image only — masks are per-channel and not
            # interchangeable).
            ctrl_ref_ch = control_record[3]
            all_control_leaves = control_record[2][ctrl_ref_ch]
            kept, rejected, reason = select_control_leaves(
                all_control_leaves,
                {ctrl_ref_ch: control_record[1][ctrl_ref_ch]},
                manual_selection=control_leaves_manual,
                outlier_mad=CONTROL_LEAF_OUTLIER_MAD,
            )
            leaves_used = kept
            kept_nums   = sorted(lf.get("leaf_number") for lf in kept)
            reject_info = [
                (lf.get("leaf_number"),
                 lf.get("_rejection_reason", "(no reason recorded)"))
                for lf in rejected
            ]
            selection = {
                "reason":   reason,
                "kept":     kept_nums,
                "rejected": reject_info,
            }
            print(f"      Selection: {reason}")
            print(f"      Kept ({len(kept)} of {len(all_control_leaves)}): "
                  f"{kept_nums if kept_nums else 'none'}")
            if rejected:
                print(f"      Rejected ({len(rejected)}):")
                for n, r in reject_info:
                    print(f"        L{n} — {r}")

        if use_fixed:
            # ── FIXED-THRESHOLD MODE ───────────────────────────────────────
            print(f"      Mode: FIXED per-channel thresholds")
            first_channels = list(records[0][1].keys()) if records else []
            thresholds = {}
            missing_from_fixed: list[str] = []
            for ch_name in first_channels:
                if ch_name in FIXED_CHANNEL_THRESHOLDS:
                    thresholds[ch_name] = _scaled_triplet(
                        FIXED_CHANNEL_THRESHOLDS[ch_name]
                    )
                else:
                    thresholds[ch_name] = fallback_scaled
                    missing_from_fixed.append(ch_name)
            if missing_from_fixed:
                print(f"      ⚠  Not present in FIXED_CHANNEL_THRESHOLDS — using "
                      f"fallback {fallback_scaled}:")
                for ch in missing_from_fixed:
                    print(f"        • {ch}")
            for ch_name, (low_t, mid_t, high_t) in thresholds.items():
                print(f"        {ch_name:15}  low > {low_t:5d}   mid > {mid_t:5d}   "
                      f"high > {high_t:5d}")
            return thresholds, caps_applied, selection

        # ── CONTROL-DERIVED (PERCENTILE) MODE ──────────────────────────────
        print(f"      Mode: CONTROL-DERIVED percentile thresholds")
        thresholds = compute_control_thresholds(
            records, CONTROL_CONDITION_NAME, CONTROL_PERCENTILES,
            interior_erode_px=THRESHOLD_INTERIOR_ERODE_PX,
            saturation_clip=scale_8bit_threshold(THRESHOLD_SATURATION_CLIP),
            control_leaves_override=(leaves_used or None),
        )
        if not thresholds:
            print(f"      ⚠  {CONTROL_CONDITION_NAME} unavailable — using fallback "
                  f"thresholds {fallback_scaled}.")
            thresholds = {ch: fallback_scaled for ch in records[0][1].keys()}
        p_low, p_mid, p_high = CONTROL_PERCENTILES
        print(f"      Percentiles used: low={p_low:g}th, mid={p_mid:g}th, "
              f"high={p_high:g}th of Control in-leaf pixel intensities")
        for ch_name, (low_t, mid_t, high_t) in thresholds.items():
            print(f"        {ch_name:15}  low > {low_t:5d}   mid > {mid_t:5d}   "
                  f"high > {high_t:5d}")

        # ── Overexposure detection and threshold ceiling ──────────────────
        # When control leaves are uniformly bright / overexposed in a channel,
        # the percentile-derived thresholds climb to near-saturation,
        # rendering the analysis blind to treatment-leaf signal at moderate
        # intensities.  Apply THRESHOLD_LOW/MID/HIGH_MAX caps (auto-scaled to
        # the current image bit depth).
        cap_low  = scale_8bit_threshold(THRESHOLD_LOW_MAX)
        cap_mid  = scale_8bit_threshold(THRESHOLD_MID_MAX)
        cap_high = scale_8bit_threshold(THRESHOLD_HIGH_MAX)
        capped_thresholds: dict[str, tuple] = {}
        for ch_name, (low_t, mid_t, high_t) in thresholds.items():
            new_low  = min(low_t,  cap_low)
            new_mid  = min(mid_t,  cap_mid)
            new_high = min(high_t, cap_high)
            new_mid  = max(new_mid,  new_low  + 1)
            new_high = max(new_high, new_mid  + 1)
            if (new_low, new_mid, new_high) != (low_t, mid_t, high_t):
                caps_applied[ch_name] = (low_t, mid_t, high_t)
            capped_thresholds[ch_name] = (new_low, new_mid, new_high)
        return capped_thresholds, caps_applied, selection

    session_thresholds: dict = {}
    session_control_selection: dict = {}
    threshold_caps_applied: dict[str, tuple] = {}
    for sk in session_keys:
        recs = [r for r in conditions_data if _group_of(r) == sk]
        th, caps, sel = _derive_session_thresholds(recs)
        session_thresholds[sk] = th
        session_control_selection[sk] = sel
        if caps:
            threshold_caps_applied.update(caps)

    # Representative values for the parameters sheet / summary printouts. With
    # a single session these ARE the run's thresholds, unchanged from before.
    channel_thresholds = session_thresholds[session_keys[0]]
    control_selection  = session_control_selection[session_keys[0]]

    if threshold_caps_applied:
        cap_low_eff  = scale_8bit_threshold(THRESHOLD_LOW_MAX)
        cap_mid_eff  = scale_8bit_threshold(THRESHOLD_MID_MAX)
        cap_high_eff = scale_8bit_threshold(THRESHOLD_HIGH_MAX)
        print(f"\n  ⚠  OVEREXPOSURE WARNING — threshold ceiling applied")
        print(f"     One or more channels produced near-saturated thresholds,")
        print(f"     which usually means the Control leaves are overexposed in")
        print(f"     those channels (uniform white/grey rather than dim with")
        print(f"     occasional bright spots). The derived thresholds have been")
        print(f"     clamped to THRESHOLD_LOW_MAX={cap_low_eff} / "
              f"MID={cap_mid_eff} / HIGH={cap_high_eff} "
              f"({IMG_BIT_DEPTH}-bit scale).")
        print(f"")
        print(f"     Affected channels (raw → capped):")
        for ch, (rl, rm, rh) in threshold_caps_applied.items():
            nl, nm, nh = channel_thresholds[ch]
            print(f"       {ch:16s}  low {rl}→{nl}   mid {rm}→{nm}   high {rh}→{nh}")
        print(f"")
        print(f"     Recommended actions (in order of preference):")
        print(f"       1. Lower THRESHOLD_SATURATION_CLIP (currently "
              f"{THRESHOLD_SATURATION_CLIP}).  Setting it to 150–180 excludes")
        print(f"          the overexposed pixels from the percentile pool,")
        print(f"          which usually resolves the inflation without capping.")
        print(f"       2. Use --control-leaves to exclude visibly overexposed")
        print(f"          control leaves from the threshold derivation pool.")
        print(f"       3. Adjust THRESHOLD_LOW_MAX / MID_MAX / HIGH_MAX to")
        print(f"          the biologically appropriate ceiling for your assay.")

    # ─── PHASE 4 ───────────────────────────────────────────────────────────
    # Analyse fluorescence with the derived thresholds + generate overlays.
    print(f"\n[4/7] Analysing fluorescence and rendering overlays…")
    all_results = []
    n_composite_rendered = 0
    for record in conditions_data:
        display_name        = record[0]
        condition_channel_images = record[1]
        channel_leaves      = record[2]
        ref_channel         = record[3]
        session_key         = record[4]

        thresholds = session_thresholds[_group_of(record)]

        df_cond = analyse_all(condition_channel_images, channel_leaves,
                              thresholds)
        all_results.append(df_cond)

        multi = len(sessions_per_condition.get(display_name, [])) > 1
        for ch_name, ch_img in condition_channel_images.items():
            low_t, mid_t, high_t = thresholds[ch_name]
            out_path = save_combined_overlay(
                ch_img, channel_leaves.get(ch_name, []),
                low_t, mid_t, high_t,
                f"{display_name} [{session_key}]" if multi else display_name,
                ch_name, OUTPUT_DIR, strain=strain,
            )
            print(f"        ✓ {os.path.basename(out_path)}")

    # Combine all results
    df = pd.concat(all_results, ignore_index=True)
    df = df.sort_values(["condition", "leaf_number"]).reset_index(drop=True)

    # Tally leaf counts (from the reference channel) for the parameters sheet.
    # Summed across sessions, since a condition's replicates are pooled.
    leaf_counts: dict = {}
    for rec in conditions_data:
        leaf_counts[rec[0]] = leaf_counts.get(rec[0], 0) + len(
            rec[2].get(rec[3], []))

    # ─── PHASE 5 ───────────────────────────────────────────────────────────
    print(f"\n[5/7] Saving results to: {OUTPUT_DIR}/")
    params_path = os.path.join(OUTPUT_DIR, "analysis_parameters.txt")
    save_parameters_sheet(channel_thresholds, leaf_counts, params_path,
                          strain=strain, bg_levels=bg_levels,
                          control_selection=control_selection,
                          threshold_caps_applied=threshold_caps_applied,
                          session_thresholds=session_thresholds,
                          sessions_per_condition=sessions_per_condition,
                          used_fixed=use_fixed)
    
    csv_path = os.path.join(OUTPUT_DIR, "fluorescence_results.csv")
    df.to_csv(csv_path, index=False)
    print(f"      Per-leaf table → {csv_path}")
    
    # Per-condition summary in TIDY LONG format: one row per
    # (condition × channel × metric) with mean, sd, n. Far easier to read,
    # sort and filter than the original wide multi-index CSV.
    metric_cols = [c for c in df.columns
                   if c not in ("condition", "leaf_number", "leaf_area_px")
                   and "__" in c]
    summary_rows = []
    for cond in conditions_list:
        sub = df[df["condition"] == cond]
        if sub.empty:
            continue
        for col in metric_cols:
            channel, metric = col.split("__", 1)
            vals = sub[col].dropna()
            if vals.empty:
                continue
            summary_rows.append({
                "condition": cond,
                "channel":   channel,
                "metric":    metric,
                "mean":      round(float(vals.mean()), 3),
                "sd":        round(float(vals.std()),  3),
                "n":         int(vals.count()),
            })
    summary_df = pd.DataFrame(summary_rows)
    # Order metrics consistently: coverage tiers, then intensity measures.
    metric_order = [
        "pct_cover", "pct_cover_mid", "pct_cover_high",
        "mean_fluor_intensity", "integrated_density", "weighted_coverage",
        "p50_intensity", "p75_intensity", "p95_intensity",
    ]
    summary_df["metric"] = pd.Categorical(
        summary_df["metric"], categories=metric_order, ordered=True
    )
    summary_df = summary_df.sort_values(
        ["condition", "channel", "metric"]
    ).reset_index(drop=True)
    summary_path = os.path.join(OUTPUT_DIR, "condition_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"      Condition summary → {summary_path}")
    
    # ─── PHASE 6 ───────────────────────────────────────────────────────────
    # Pairwise statistical tests (saved before plots so they're available
    # if downstream tools want the table separately).
    print(f"\n[6/7] Pairwise statistical comparisons "
          f"(Kruskal–Wallis + Mann–Whitney U, Holm-corrected)…")
    channels_from_df = order_channels(list(dict.fromkeys(
        c.split("__")[0] for c in df.columns if "__" in c)))
    metrics_for_stats = (
        "pct_cover", "pct_cover_mid", "pct_cover_high",
        "weighted_coverage",
        "mean_fluor_intensity",
        "p50_intensity", "p75_intensity", "p95_intensity",
    )
    all_stats = []
    for ch in channels_from_df:
        for metric in metrics_for_stats:
            all_stats.extend(pairwise_stats(df, conditions_list, ch, metric))

    stats_df = pd.DataFrame(all_stats)
    stats_path = os.path.join(OUTPUT_DIR, "statistical_tests.csv")
    stats_df.to_csv(stats_path, index=False)
    print(f"      Statistical tests → {stats_path}")

    # ─── PHASE 7 ───────────────────────────────────────────────────────────
    print(f"\n[7/7] Creating plots…")
    plot_path = os.path.join(OUTPUT_DIR, "fluorescence_plots.png")
    save_plots(df, conditions_list, plot_path)

    intensity_plot_path = os.path.join(OUTPUT_DIR, "intensity_profile_plots.png")
    save_intensity_plots(
        df, conditions_list, channel_thresholds, CONTROL_PERCENTILES,
        intensity_plot_path,
    )

    # Console summary
    print(f"\nResults Summary")
    print("\n" + "═" * 70)
    print("  FLUORESCENCE DATA BY CONDITION")
    print("═" * 70)
    
    pct_cols = [c for c in df.columns if c.endswith("__pct_cover")]

    for cond in conditions_list:
        sub = df[df["condition"] == cond]
        if sub.empty:
            continue
        print(f"\n  {cond}  (n = {len(sub)} leaves)")
        print("  " + "─" * 66)

        for pcol in sorted(pct_cols):
            ch = pcol.split("__")[0]
            mid_col  = f"{ch}__pct_cover_mid"
            high_col = f"{ch}__pct_cover_high"
            p95_col  = f"{ch}__p95_intensity"

            p_mean   = sub[pcol].mean()
            mid_mean = sub[mid_col].mean()  if mid_col  in sub.columns else float("nan")
            hi_mean  = sub[high_col].mean() if high_col in sub.columns else float("nan")
            p95_mean = sub[p95_col].mean()  if p95_col  in sub.columns else float("nan")

            print(f"    {ch:15}   "
                  f"low: {p_mean:5.1f}%   "
                  f"mid: {mid_mean:5.1f}%   "
                  f"high: {hi_mean:5.1f}%   "
                  f"p95: {p95_mean:5.1f}")
    
    # Pairwise significance summary (low / mid / high / p95)
    print("\n" + "═" * 70)
    print("  PAIRWISE COMPARISONS")
    print("  (Kruskal–Wallis + Mann–Whitney U, Holm-corrected; "
          "stars: * <0.05, ** <0.01, *** <0.001, **** <0.0001)")
    print("═" * 70)
    summary_metrics = [
        ("pct_cover",      "% cover (low,  >30)"),
        ("pct_cover_mid",  "% cover (mid,  >90)"),
        ("pct_cover_high", "% cover (high, >180)"),
        ("p95_intensity",  "95th-pct intensity"),
    ]
    for metric_key, metric_label in summary_metrics:
        rows_for_metric = [r for r in all_stats if r["metric"] == metric_key]
        if not rows_for_metric:
            continue
        print(f"\n  ▸ {metric_label}")
        for ch in channels_from_df:
            ch_rows = [r for r in rows_for_metric if r["channel"] == ch]
            if not ch_rows:
                continue
            omni_H = ch_rows[0]["omnibus_H"]
            omni_p = ch_rows[0]["omnibus_p"]
            print(f"    {ch}   (Kruskal–Wallis: H = {omni_H}, p = {omni_p})")
            for r in ch_rows:
                print(f"        {r['condition_a']:12} vs {r['condition_b']:12}  "
                      f"p = {r['post_hoc_p']:8.4f}   {r['significance']}")

    if misregistration_flags:
        print("\n" + "═" * 70)
        print("  ⚠  MIS-REGISTERED LEAVES — EXCLUDED PER CHANNEL")
        print("═" * 70)
        print("  These leaves sit in the wrong place in the listed channel (they")
        print("  moved between exposures). Their measurement for that channel was")
        print("  dropped (blank in the CSV) and drawn in magenta with an ✗ on the")
        print("  overlay. The leaf's other channels are unaffected.")
        for cond, items in misregistration_flags.items():
            for n, chs in items:
                print(f"     {cond:12}  L{n:<3} {', '.join(chs)}")

    if registration_flags:
        print("\n" + "═" * 70)
        print("  ⚠  CHANNEL REGISTRATION — LOW CONFIDENCE")
        print("═" * 70)
        print("  These channels could not be confidently aligned to the")
        print(f"  reference frame (ncc < {REGISTER_MIN_NCC}). Their per-leaf masks")
        print("  may be offset from the actual leaf — check these overlays by eye")
        print("  and treat their numbers with caution:")
        for cond, chans in registration_flags.items():
            for ch, (ncc, scale) in chans.items():
                print(f"     {cond:12}  {ch:14}  ncc={ncc:.2f}  scale={scale:.2f}")

    print("\n" + "═" * 70)
    print("  ✓ Analysis complete.\n")
    return df


if __name__ == "__main__":
    main()
