# Experiment: simple matchers & window sizes

How much does the **window size** matter for stereo matching, and how far do
simple from-scratch matchers get compared with OpenCV?

## What a "window" is

To find a pixel's disparity, the matcher compares a small square **patch
(the window)** around it in the left image with patches along the same row of
the right image, one shift `d` at a time. The shift with the lowest matching
cost wins. Small windows keep sharp edges but are noisy on plain surfaces;
large windows are reliable on plain surfaces but blur object boundaries.

## Methods

| Method | Type | Notes |
|---|---|---|
| SAD | from scratch | sum of absolute differences |
| SSD | from scratch | sum of squared differences |
| ZNCC | from scratch | zero-mean normalised cross-correlation (brightness invariant) |
| Census | from scratch | 7×7 census transform + Hamming distance |
| OpenCV-BM | OpenCV | `StereoBM`, `blockSize` = window (≥ 5) |
| OpenCV-SGBM | OpenCV | `StereoSGBM` 3-way, `blockSize` = window |
| RAFT-Stereo | deep learning | optional, pretrained, CPU (`--raft`) |

The from-scratch matchers (`simple_matchers.py`) all use box-filter aggregation
over the window, winner-take-all and parabola sub-pixel refinement — no
left-right check, no smoothing. Window sizes: 3, 5, 7, 11, 15, 21.

Evaluation reuses `stereo_pipeline.evaluate_disparity` inside **one fixed
region for every method** (the OpenCV valid-disparity ROI for the largest
window). Errors are also split into **low-texture** (local 7×7 std < 4 grey
levels) and **textured** pixels.

## Run

From the repository root:

```bash
# Spring (default: 10 scenes x 3 frames, same pairs as classical_baseline_30)
python experiments/simple_methods/run_simple_experiment.py --data /path/to/dataset

# Build the 4-page PDF -> reports/<name>.pdf
python experiments/simple_methods/make_report.py --name simple_methods_window_sweep
```

Useful options: `--windows 3 5 7 11 15 21`, `--workers 4`, `--num-scenes`,
`--frames-per-scene`, `--dataset-name` (label in the report), `--raft`.

The Middlebury run in `results/middlebury_window_sweep/` used the local
Middlebury 2021 scenes re-arranged into the Spring folder layout
(`im0.png` → `frame_left`, `im1.png` → `frame_right`, `disp0.pfm` → `.dsp5`).

### Optional: RAFT-Stereo

Clone [princeton-vl/RAFT-Stereo](https://github.com/princeton-vl/RAFT-Stereo)
and unzip its `models.zip` **next to** this repository:

```text
<parent>/third_party/RAFT-Stereo/
<parent>/third_party/raft_models/raftstereo-sceneflow.pth
```

(or set `RAFT_STEREO_DIR` / `RAFT_WEIGHTS_DIR`), install `torch`, then add `--raft`.

## Outputs

| File | Content |
|---|---|
| `results/<name>/metrics.csv` | one row per pair × method × window |
| `results/<name>/summary_overall.csv` | scene-averaged results |
| `results/<name>/run_config.json` | pairs, settings, versions |
| `reports/<name>.pdf` | 4-page report |
