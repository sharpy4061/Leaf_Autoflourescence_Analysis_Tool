# Leaf autofluorescence analyser

Quantifies stress-related autofluorescence in *Medicago* leaves imaged on a
Bio-Rad ChemiDoc, and reports it per leaf, per channel and per condition with
statistics and annotated overlay images.

Written for a masters project comparing plant genotypes (A17, DZA, RNIL-174,
SNIL) under aphid infestation, but nothing in the pipeline is specific to that
dataset — channels, conditions and strains are all discovered from the files.

---

## What it measures

Leaves are segmented once from a max-projection across all channels (so a leaf
that is dim in one channel is still found), then each channel is measured
inside that leaf outline.

| Channel | Excitation | Detected | What it reports |
|---|---|---|---|
| DyLight 488 | ~470 nm | ~530 nm | green autofluorescence (cell wall / phenolics) |
| SYPRO Ruby | ~530 nm | ~605 nm | brightest, most leaf-shaped — used as the registration reference |
| IRDye 800CW | ~630 nm | ~800 nm | far-red / chlorophyll-associated signal |
| Cy5.5 | ~670 nm | ~700 nm | chlorophyll — analysed separately, see below |

Per leaf and channel, on **background-subtracted** pixels:

- `pct_cover`, `pct_cover_mid`, `pct_cover_high` — % of leaf area above the
  low / mid / high intensity tier
- `mean_fluor_intensity`, `integrated_density` — brightness of the signal
  pixels, measured as **excess above the low threshold**, so a control leaf
  with no real signal sits near zero by construction
- `weighted_coverage` — area × brightness in one dimensionless 0–100 score;
  rises only when fluorescence is both widespread *and* strong
- `p50/p75/p95_intensity` — intensity distribution over the whole leaf

---

## Usage

```bash
python3 autofluorescence_analyser2.0.py
```

With no arguments it opens a folder picker. Useful flags:

```bash
--base-dir "<folder>"          # skip the picker
--no-gui                       # never open a dialog (for scripts)
--control "<folder-or-prefix>" # which condition is the control
--exclude-leaves "ps01:1,2 n116:3"   # drop specific leaves, any condition
--control-leaves "1,3,5"       # restrict threshold derivation to these leaves
```

### Dataset layouts

Both are detected automatically:

```
dataset/                          dataset/
  control/                          ctrl 29.7(SYPRO Ruby).tif
    ...(SYPRO Ruby).tif             ctrl 29.7(DyLight 488).tif
  infested/                         n116 29.7(SYPRO Ruby).tif
    ...(SYPRO Ruby).tif             ps01 29.7(SYPRO Ruby).tif
```
one folder per condition        conditions in the filename

If the folder you pick contains **strain** folders (each with its own set of
conditions), every strain is analysed in turn, each writing its own results —
this stops genotypes being compared as though they were treatments.

---

## Removing anomalous leaves

Every run writes a numbered leaf map per condition:

```
fluorescence_results/_leaf_qc_<condition>.png
```

On a terminal you are then offered the chance to drop bad leaves — merged
blobs, leaves clipped by the frame edge, or ones that moved between exposures:

```
> ps01:3,5  n116:2
```

An excluded leaf is removed from **every** channel and every downstream step:
background estimation, threshold derivation, metrics, overlays and statistics.
For reproducible/scripted runs use `--exclude-leaves` with the same syntax,
which skips the prompt entirely.

---

## Companion scripts

```bash
python3 compare_strains.py --parent "<dataset>"        # or --pick
```
Finds every strain's results underneath a folder and draws grouped
cross-strain comparisons (`cross_strain_comparison.png` + summary CSV).

```bash
python3 chlorophyll_degradation.py --parent "<dataset>"
```
Measures chlorophyll **loss** from the Cy5.5 images. This channel is inverted —
intact chlorophyll is bright and degraded tissue appears as dark spots — so
each leaf is compared against itself (its own 75th-percentile brightness is the
healthy baseline). A region counts as a lesion when it is both dark enough
*and* compact enough to be a blob rather than a vein shadow; that shape test is
what separates real damage from normal leaf anatomy.

---

## How it works

1. **Channel registration** — the ChemiDoc crops each channel to a different
   sensor window, so channels do not pixel-overlay. Each is aligned to SYPRO
   Ruby by scale + translation found from leaf-mask cross-correlation. The mask
   is built from a percentile-stretched view so saturated fluorescent foci
   cannot swamp the dim leaf body.
2. **Segmentation** — threshold, then an aggressive opening to break petioles
   and leaf-to-leaf bridges, a merge-guarded closing to fill vein gaps, and
   filters on area, aspect ratio and solidity. Touching leaves are split by a
   distance-transform watershed, and each leaf edge is refined against its own
   local brightness.
3. **Per-leaf refinement** — every leaf mask is individually snapped onto each
   channel's actual leaf, so residual offsets do not bias measurements.
4. **Background subtraction** — the median of non-leaf pixels, per image.
5. **Statistics** — Kruskal–Wallis with Mann–Whitney U post-hoc (Holm
   corrected). Non-parametric because the per-leaf metrics are small-n, skewed
   and floor-bounded at zero in controls, which breaks ANOVA's assumptions.
   With two conditions this reduces to a single Mann–Whitney U, matching
   `compare_strains.py` so the per-strain and cross-strain stars agree.

Automatic disqualification of "mis-registered" leaves is **off** by default
(`AUTO_DISQUALIFY_MISREGISTERED`): the heuristics could invent or drop leaves,
so removal is manual and explicit.

---

## Outputs

```
fluorescence_results/
  fluorescence_results.csv     per-leaf, per-channel metrics
  condition_summary.csv        tidy mean / sd / n
  statistical_tests.csv        every pairwise comparison with p-values
  fluorescence_plots.png       coverage + weighted coverage, with significance
  intensity_profile_plots.png  tier coverage + peak intensity
  overlay_*.png                leaf outlines and signal tiers, per channel
  _leaf_qc_*.png               numbered leaf map, per condition
  analysis_parameters.txt      every setting used, for the methods section
```

`analysis_parameters.txt` records the full configuration of each run and is
intended to be quotable directly in a methods section.

---

## Requirements

Python 3.9+, with `numpy`, `pandas`, `opencv-python`, `matplotlib`, `scipy`
and `tifffile`. Handles 8-bit and 16-bit TIFFs; thresholds are configured on a
0–255 scale and scaled to the image's bit depth automatically.
