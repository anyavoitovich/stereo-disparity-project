#!/usr/bin/env python3
"""RUNNER: configure and launch experiments. Do not edit stereo_pipeline.py.

To run:
    python run_experiment.py
or override the dataset directory by dragging it from Finder after --data:
    python run_experiment.py --data /path/to/dataset

The extracted Spring dataset is READ IN PLACE (including iCloud). Nothing
is extracted, moved, or copied. Only results are written locally.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from stereo_pipeline import SpringDataset, StereoExperiment, save_comparison


# ========================================================================
# SETTINGS: usually change ONLY this section.
# ========================================================================
DATASET_DIR = None  # None = find iCloud Downloads/dataset automatically.
# Or set an exact path:
# DATASET_DIR = Path.home() / "Library/Mobile Documents/com~apple~CloudDocs/Downloads/dataset"

RESULT_NAME = "spring_pilot_10_scenes"  # local output: results/<RESULT_NAME>
SCENE_IDS = None       # None = any; or ["0001", "0003", "0007"]
NUMBER_OF_SCENES = 10  # 1 = one sequence; 10 = ten; None = all sequences
FRAMES_PER_SCENE = 1   # 1 = first frame; 3 = first, middle, last
IMAGE_SCALE = 0.5      # images 1920x1080 -> 960x540 for quicker experiments
MAX_DISPARITY = 256    # fixed search range; multiple of 16; SAME for both methods
METHODS = ("StereoBM", "StereoSGBM")
BM_BLOCK_SIZE = 15
SGBM_BLOCK_SIZE = 5
SAVE_NUMPY = False      # True if you want numerical disparity matrices saved
# ========================================================================


METRICS = (
    "ROI_EPE_valid_px", "ROI_Bad3_pct", "ROI_Coverage_pct",
    "ROI_GT_in_search_pct", "ROI_area_pct", "GT_excluded_by_ROI_pct",
    "Full_Bad3_pct", "Full_Coverage_pct", "runtime_sec"
)


def find_dataset(cli_path: str | None) -> Path:
    if cli_path is not None:
        path = Path(cli_path).expanduser()
    elif DATASET_DIR is not None:
        path = Path(DATASET_DIR).expanduser()
    else:
        cloud = Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs"
        candidates = [
            cloud / "Downloads" / "dataset",
            cloud / "Downloads" / "Downloads" / "dataset",
            Path.home() / "Downloads" / "dataset",
        ]
        path = next((candidate for candidate in candidates if candidate.is_dir()), candidates[0])
    if not path.is_dir():
        raise FileNotFoundError(
            f"DATASET NOT FOUND at:\n  {path}\n"
            "To avoid escaping problems, type 'python run_experiment.py --data ', "
            "then drag the dataset folder from Finder into Terminal and press Enter. "
            "Do not add quotes to the automatically inserted path."
        )
    return path.resolve()


def scene_frame_selection(keys: list[tuple[str, str]], *, scene_ids, max_scenes, per_scene):
    """Select N different scenes, with evenly spaced frames within each scene."""
    grouped = defaultdict(list)
    for scene, frame in keys:
        grouped[scene].append((scene, frame))
    scenes = sorted(grouped)
    if scene_ids is not None:
        selected_ids = [str(s).zfill(4) for s in scene_ids]
        unavailable = [s for s in selected_ids if s not in grouped]
        if unavailable:
            raise ValueError(f"Scene(s) not found: {unavailable}. Available: {scenes}")
        scenes = [s for s in selected_ids if s in grouped]
    if max_scenes is not None:
        if max_scenes < 1:
            raise ValueError("NUMBER_OF_SCENES must be >= 1, or None for all")
        scenes = scenes[:max_scenes]
    if per_scene < 1:
        raise ValueError("FRAMES_PER_SCENE must be >= 1")
    selected = []
    for scene in scenes:
        frames = sorted(grouped[scene])
        take = min(per_scene, len(frames))
        if take == 1:
            chosen = [frames[0]]  # first frame for a one-frame quick test
        else:
            idx = np.linspace(0, len(frames) - 1, num=take).round().astype(int)
            chosen = [frames[i] for i in dict.fromkeys(idx)]
        selected.extend(chosen)
    return selected


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _average(rows, field):
    vals = [float(r[field]) for r in rows if r.get(field) is not None
            and isinstance(r[field], (float, int)) and math.isfinite(float(r[field]))]
    return round(float(np.mean(vals)), 5) if vals else ""


def write_summaries(results_dir: Path, rows: list[dict]):
    """Each scene has the same weight in the OVERALL summary."""
    per_scene = defaultdict(list)
    for row in rows:
        per_scene[(row["scene"], row["method"])].append(row)
    scene_rows = []
    for (scene, method), group in sorted(per_scene.items()):
        record = {"scene": scene, "method": method, "frames": len(group)}
        record.update({m: _average(group, m) for m in METRICS})
        scene_rows.append(record)
    write_csv(results_dir / "summary_by_scene.csv", scene_rows)

    per_method = defaultdict(list)
    for row in scene_rows:
        per_method[row["method"]].append(row)
    overall_rows = []
    for method, group in sorted(per_method.items()):
        record = {"method": method, "scenes": len(group), "frames": sum(int(r["frames"]) for r in group)}
        record.update({m: _average(group, m) for m in METRICS})
        overall_rows.append(record)
    write_csv(results_dir / "summary_overall.csv", overall_rows)
    return overall_rows


def new_result_folder(name):
    """Never silently overwrite the result of an earlier run."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
        raise ValueError("RESULT_NAME must use letters, numbers, underscore, dash or dot")
    base = Path(__file__).resolve().parent / "results"
    path = base / name
    idx = 2
    while path.exists():
        path = base / f"{name}_{idx}"
        idx += 1
    path.mkdir(parents=True)
    return path


def parse_args():
    p = argparse.ArgumentParser(description="Run classical stereo baselines on already-extracted Spring data")
    p.add_argument("--data", help="Override DATASET_DIR; Finder drag/drop path is accepted")
    p.add_argument("--name", default=RESULT_NAME, help="Result folder name")
    p.add_argument("--num-scenes", type=int, default=NUMBER_OF_SCENES)
    p.add_argument("--frames-per-scene", type=int, default=FRAMES_PER_SCENE)
    p.add_argument("--scale", type=float, default=IMAGE_SCALE)
    p.add_argument("--max-disp", type=int, default=MAX_DISPARITY)
    return p.parse_args()


def main():
    args = parse_args()
    root = find_dataset(args.data)
    print(f"\nDATASET (read only): {root}\n", flush=True)
    dataset = SpringDataset(root)
    keys = dataset.matched_keys()
    if not keys:
        raise ValueError("No matching left / right / ground-truth files found")
    selected = scene_frame_selection(
        keys, scene_ids=SCENE_IDS, max_scenes=args.num_scenes,
        per_scene=args.frames_per_scene,
    )
    if not selected:
        raise ValueError("Nothing selected: check SCENE_IDS / NUMBER_OF_SCENES")
    run_dir = new_result_folder(args.name)
    experiment = StereoExperiment(
        methods=METHODS, num_disparities=args.max_disp,
        bm_block=BM_BLOCK_SIZE, sgbm_block=SGBM_BLOCK_SIZE,
    )
    settings = {
        "dataset_root": str(root), "run_directory": str(run_dir),
        "created": datetime.now().isoformat(timespec="seconds"),
        "selected_pairs": selected, "scenes": len({s for s, _ in selected}),
        "image_scale": args.scale, "num_disparities": args.max_disp,
        "methods": list(METHODS), "bm_block": BM_BLOCK_SIZE, "sgbm_block": SGBM_BLOCK_SIZE,
        "evaluation": "Identical OpenCV common valid disparity ROI for both methods. ROI invalid predictions are failures. Full-frame stats also provided.",
        "note": "Fixed search range. ROI excludes geometrically unmatchable borders; no inpainting. GT=0 and NaN ignored.",
        "opencv": cv2.__version__, "numpy": np.__version__,
    }
    (run_dir / "run_config.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    print(f"Matched pairs in dataset: {len(keys)}")
    print(f"Selected: {len(selected)} pairs from {settings['scenes']} scenes")
    print(f"RESULTS: {run_dir}")
    print(f"Methods: {', '.join(METHODS)} | search=0..{args.max_disp} px | scale={args.scale}\n")

    rows, failures = [], []
    for number, key in enumerate(selected, start=1):
        scene, frame = key
        print(f"[{number}/{len(selected)}] scene={scene} frame={frame}", flush=True)
        try:
            pair = dataset.load_pair(key, scale=args.scale)
            roi = experiment.common_roi(pair)
            print(f"  Common evaluation ROI x={roi[0]}, y={roi[1]}, "
                  f"width={roi[2]}, height={roi[3]}")
            predicted = experiment.predict(pair)
            evaluated = experiment.evaluate(pair, predicted, roi)
            for method, (_, seconds) in predicted.items():
                scores = evaluated[method][0]
                row = {"scene": scene, "frame": frame, "method": method,
                       "width": pair.left.shape[1], "height": pair.left.shape[0],
                       "max_disp": args.max_disp, "runtime_sec": round(seconds, 5),
                       "roi_x": roi[0], "roi_y": roi[1], "roi_width": roi[2], "roi_height": roi[3],
                       **scores}
                rows.append(row)
                print(f"  {method:10s}: ROI EPE={scores['ROI_EPE_valid_px']:.3f}px; "
                      f"ROI Bad3={scores['ROI_Bad3_pct']:.2f}%; "
                      f"ROI Coverage={scores['ROI_Coverage_pct']:.1f}%; "
                      f"Full Bad3={scores['Full_Bad3_pct']:.2f}%; "
                      f"Runtime={seconds:.3f}s")
                if scores["ROI_GT_in_search_pct"] < 90:
                    print(f"  WARNING: only {scores['ROI_GT_in_search_pct']:.1f}% of GT disparities "
                          f"are within the configured search range 0..{args.max_disp} px")
            save_comparison(run_dir / f"scene_{scene}_frame_{frame}", pair,
                            predicted, evaluated, args.max_disp, SAVE_NUMPY, roi)
        except (OSError, ValueError, RuntimeError, cv2.error, KeyError) as exc:
            failures.append({"scene": scene, "frame": frame, "error": str(exc)})
            print(f"  FAILED: {exc}", flush=True)
        # Write after EVERY pair; protects results if iCloud disconnects later.
        write_csv(run_dir / "metrics.csv", rows)
        write_csv(run_dir / "failed_pairs.csv", failures)
    if not rows:
        raise RuntimeError(f"All selected pairs failed. Check messages above. Results folder: {run_dir}")
    summary = write_summaries(run_dir, rows)
    print("\nOVERALL summary (scene-averaged):")
    for score in summary:
        print(f"  {score['method']:10s}: ROI EPE={score['ROI_EPE_valid_px']} px; "
              f"ROI Bad3={score['ROI_Bad3_pct']}%; ROI Coverage={score['ROI_Coverage_pct']}%; "
              f"Full Bad3={score['Full_Bad3_pct']}%")
    print(f"\nDONE! Open:\n  {run_dir / 'summary_overall.csv'}\n  {run_dir / 'metrics.csv'}")
    if failures:
        print(f"WARNING: {len(failures)} pair(s) failed; see {run_dir / 'failed_pairs.csv'}")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError, OSError, cv2.error) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
