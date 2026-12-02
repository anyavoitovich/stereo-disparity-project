#!/usr/bin/env python3
"""Experiment: simple local matchers (SAD/SSD/ZNCC/Census + WTA) vs OpenCV BM/SGBM,
swept over several window sizes, by default on the same Spring pairs as classical_baseline_30.

Run from the repository root:
    python experiments/simple_methods/run_simple_experiment.py --data /path/to/dataset
Optional deep-learning baseline (pretrained RAFT-Stereo on CPU, slow):
    python experiments/simple_methods/run_simple_experiment.py --data /path/to/dataset --raft
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))  # stereo_pipeline.py / run_experiment.py
sys.path.insert(0, str(HERE))

from stereo_pipeline import SpringDataset, evaluate_disparity, roi_as_mask  # noqa: E402
from run_experiment import scene_frame_selection  # noqa: E402
from simple_matchers import METHODS as SIMPLE_METHODS, compute_disparity  # noqa: E402

TEXTURE_WINDOW = 7       # local std window for the low-texture mask
TEXTURE_THRESHOLD = 4.0  # grey levels; std below this = low texture
EXAMPLE_PAIRS = 3        # save predictions of the first N pairs for the report


def opencv_disparity(method: str, gray_l, gray_r, window: int, max_disp: int):
    if method == "OpenCV-BM":
        model = cv2.StereoBM_create(numDisparities=max_disp, blockSize=window)
        model.setMinDisparity(0)
        model.setTextureThreshold(10)
        model.setUniquenessRatio(5)
        model.setSpeckleWindowSize(0)
    else:
        model = cv2.StereoSGBM_create(
            minDisparity=0, numDisparities=max_disp, blockSize=window,
            P1=8 * window ** 2, P2=32 * window ** 2, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=0, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disp = model.compute(gray_l, gray_r).astype(np.float32) / 16.0
    disp[disp < 0] = np.nan
    return disp


def configurations(windows):
    configs = []
    for w in windows:
        for m in SIMPLE_METHODS:
            configs.append((m, w))
        if w >= 5:
            configs.append(("OpenCV-BM", w))
        configs.append(("OpenCV-SGBM", w))
    return configs


def low_texture_mask(gray: np.ndarray) -> np.ndarray:
    g = gray.astype(np.float32)
    mean = cv2.boxFilter(g, -1, (TEXTURE_WINDOW,) * 2)
    var = cv2.boxFilter(g * g, -1, (TEXTURE_WINDOW,) * 2) - mean ** 2
    return np.sqrt(np.maximum(var, 0)) < TEXTURE_THRESHOLD


def region_scores(pred, gt, mask):
    n = int(mask.sum())
    if n == 0:
        return math.nan, math.nan
    valid = np.isfinite(pred) & (pred >= 0)
    err = np.abs(pred - gt)
    bad = mask & (~valid | (err > 3))
    good = mask & valid
    epe = float(err[good].mean()) if good.any() else math.nan
    return epe, 100 * int(bad.sum()) / n


def process_pair(job):
    """Runs in a worker process: all configurations on one stereo pair."""
    cv2.setNumThreads(1)  # single-threaded timings for every method (fair runtime)
    (root, key, scale, max_disp, configs, roi, save_dir) = job
    dataset = SpringDataset(root) if not hasattr(process_pair, "ds") else process_pair.ds
    process_pair.ds = dataset
    pair = dataset.load_pair(tuple(key), scale=scale)
    gray_l = cv2.cvtColor(pair.left, cv2.COLOR_BGR2GRAY)
    gray_r = cv2.cvtColor(pair.right, cv2.COLOR_BGR2GRAY)
    roi_mask = roi_as_mask(gray_l.shape, roi)
    gt_ok = np.isfinite(pair.gt) & (pair.gt > 0) & roi_mask
    low_tex = low_texture_mask(gray_l)
    rows, preds = [], {}
    for method, window in configs:
        t0 = time.perf_counter()
        if method in SIMPLE_METHODS:
            pred = compute_disparity(gray_l, gray_r, method, window, max_disp)
        else:
            pred = opencv_disparity(method, gray_l, gray_r, window, max_disp)
        runtime = time.perf_counter() - t0
        scores = evaluate_disparity(pred, pair.gt, max_disp, roi_mask)[0]
        lt_epe, lt_bad = region_scores(pred, pair.gt, gt_ok & low_tex)
        tx_epe, tx_bad = region_scores(pred, pair.gt, gt_ok & ~low_tex)
        rows.append({
            "scene": pair.scene, "frame": pair.frame, "method": method, "window": window,
            "EPE_px": scores["ROI_EPE_valid_px"], "Bad3_pct": scores["ROI_Bad3_pct"],
            "Coverage_pct": scores["ROI_Coverage_pct"],
            "LowTex_EPE_px": lt_epe, "LowTex_Bad3_pct": lt_bad,
            "Textured_EPE_px": tx_epe, "Textured_Bad3_pct": tx_bad,
            "LowTex_share_pct": 100 * float((gt_ok & low_tex).sum()) / max(1, int(gt_ok.sum())),
            "runtime_sec": runtime,
        })
        preds[f"{method}|{window}"] = pred.astype(np.float16)
    if save_dir is not None:
        np.savez_compressed(
            Path(save_dir) / f"pred_{pair.scene}_{pair.frame}.npz",
            left=cv2.cvtColor(pair.left, cv2.COLOR_BGR2RGB), gt=pair.gt.astype(np.float16),
            left_gray=gray_l, right_gray=gray_r,
            low_tex=low_tex, roi=np.array(roi), **preds)
    return rows


def run_raft(root, keys, scale, max_disp, roi, save_dir, iters):
    from raft_wrapper import RaftStereoCPU
    net = RaftStereoCPU(iters=iters)
    dataset = SpringDataset(root)
    rows = []
    for i, key in enumerate(keys):
        pair = dataset.load_pair(tuple(key), scale=scale)
        gray_l = cv2.cvtColor(pair.left, cv2.COLOR_BGR2GRAY)
        roi_mask = roi_as_mask(gray_l.shape, roi)
        gt_ok = np.isfinite(pair.gt) & (pair.gt > 0) & roi_mask
        low_tex = low_texture_mask(gray_l)
        t0 = time.perf_counter()
        pred = net(pair.left, pair.right)
        runtime = time.perf_counter() - t0
        scores = evaluate_disparity(pred, pair.gt, max_disp, roi_mask)[0]
        lt_epe, lt_bad = region_scores(pred, pair.gt, gt_ok & low_tex)
        tx_epe, tx_bad = region_scores(pred, pair.gt, gt_ok & ~low_tex)
        rows.append({
            "scene": pair.scene, "frame": pair.frame, "method": "RAFT-Stereo", "window": 0,
            "EPE_px": scores["ROI_EPE_valid_px"], "Bad3_pct": scores["ROI_Bad3_pct"],
            "Coverage_pct": scores["ROI_Coverage_pct"],
            "LowTex_EPE_px": lt_epe, "LowTex_Bad3_pct": lt_bad,
            "Textured_EPE_px": tx_epe, "Textured_Bad3_pct": tx_bad,
            "LowTex_share_pct": 100 * float((gt_ok & low_tex).sum()) / max(1, int(gt_ok.sum())),
            "runtime_sec": runtime,
        })
        if i < EXAMPLE_PAIRS:
            np.savez_compressed(Path(save_dir) / f"raft_{pair.scene}_{pair.frame}.npz",
                                pred=pred.astype(np.float16))
        print(f"  RAFT [{i+1}/{len(keys)}] {key} EPE={scores['ROI_EPE_valid_px']:.2f} "
              f"Bad3={scores['ROI_Bad3_pct']:.1f}% t={runtime:.1f}s", flush=True)
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


METRICS = ("EPE_px", "Bad3_pct", "Coverage_pct", "LowTex_EPE_px", "LowTex_Bad3_pct",
           "Textured_EPE_px", "Textured_Bad3_pct", "runtime_sec")


def summarize(rows):
    """Average frames within a scene, then scenes equally (same as run_experiment.py)."""
    per_scene = defaultdict(list)
    for r in rows:
        per_scene[(r["method"], r["window"], r["scene"])].append(r)
    scene_avg = defaultdict(list)
    for (m, w, _), grp in per_scene.items():
        scene_avg[(m, w)].append({k: np.nanmean([g[k] for g in grp]) for k in METRICS})
    out = []
    for (m, w), grp in sorted(scene_avg.items(), key=lambda x: (x[0][0], x[0][1])):
        rec = {"method": m, "window": w, "scenes": len(grp)}
        rec.update({k: round(float(np.nanmean([g[k] for g in grp])), 4) for k in METRICS})
        out.append(rec)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--name", default="simple_methods_window_sweep")
    p.add_argument("--num-scenes", type=int, default=10)
    p.add_argument("--frames-per-scene", type=int, default=3)
    p.add_argument("--scale", type=float, default=0.5)
    p.add_argument("--max-disp", type=int, default=256)
    p.add_argument("--windows", type=int, nargs="+", default=[3, 5, 7, 11, 15, 21])
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--dataset-name", default="Spring", help="label used in the report")
    p.add_argument("--raft", action="store_true", help="also run pretrained RAFT-Stereo on CPU")
    p.add_argument("--raft-iters", type=int, default=32)
    args = p.parse_args()

    out = REPO / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "examples").mkdir(exist_ok=True)

    dataset = SpringDataset(args.data)
    keys = scene_frame_selection(dataset.matched_keys(), scene_ids=None,
                                 max_scenes=args.num_scenes, per_scene=args.frames_per_scene)
    first = dataset.load_pair(keys[0], scale=args.scale)
    h, w = first.left.shape[:2]
    # ONE fixed evaluation region for every method/window (largest window -> most conservative)
    roi = tuple(int(v) for v in cv2.getValidDisparityROI(
        (0, 0, w, h), (0, 0, w, h), 0, args.max_disp, max(args.windows)))
    configs = configurations(args.windows)
    print(f"{len(keys)} pairs x {len(configs)} configurations, ROI={roi}, workers={args.workers}")

    config = {
        "created": datetime.now().isoformat(timespec="seconds"), "dataset_root": str(args.data),
        "dataset_name": args.dataset_name,
        "selected_pairs": keys, "image_size": [w, h], "scale": args.scale,
        "max_disp": args.max_disp, "windows": args.windows, "roi_xywh": roi,
        "configurations": configs, "census_window": 7, "subpixel": "parabola fit (simple methods)",
        "texture_mask": f"local std in {TEXTURE_WINDOW}x{TEXTURE_WINDOW} < {TEXTURE_THRESHOLD} grey levels",
        "runtime_note": "each method single-threaded (cv2.setNumThreads(1)); pairs run in parallel processes",
        "hardware": platform.processor(), "cpu_count": os.cpu_count(),
        "opencv": cv2.__version__, "numpy": np.__version__, "raft": args.raft,
    }
    (out / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    jobs = [(args.data, k, args.scale, args.max_disp, configs, roi,
             str(out / "examples") if i < EXAMPLE_PAIRS else None) for i, k in enumerate(keys)]
    rows, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(process_pair, j): j[1] for j in jobs}
        for n, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            rows.extend(fut.result())
            print(f"[{n}/{len(keys)}] {key} done ({time.time()-t0:.0f}s elapsed)", flush=True)
            write_csv(out / "metrics.csv", rows)

    if args.raft:
        rows.extend(run_raft(args.data, keys, args.scale, args.max_disp, roi,
                             out / "examples", args.raft_iters))
    rows.sort(key=lambda r: (r["scene"], r["frame"], r["method"], r["window"]))
    write_csv(out / "metrics.csv", rows)
    summary = summarize(rows)
    write_csv(out / "summary_overall.csv", summary)
    print("\nmethod        window   EPE   Bad3%  LowTexBad3%  runtime")
    for s in summary:
        print(f"{s['method']:13s} {s['window']:4d} {s['EPE_px']:7.2f} {s['Bad3_pct']:6.2f} "
              f"{s['LowTex_Bad3_pct']:8.2f} {s['runtime_sec']:8.3f}s")
    print(f"\nResults: {out}")


if __name__ == "__main__":
    main()
