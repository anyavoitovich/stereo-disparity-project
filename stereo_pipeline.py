"""Reusable stereo-matching pipeline for the *extracted* Spring dataset.

Contains NO run configuration and NO ZIP handling.
Public objects:
    SpringDataset(root)
    StereoExperiment(scale, max_disparity, methods, ...)

Spring disparity (.dsp5) is 2x image resolution but its displacement
values already refer to the native 1920px-wide RGB image coordinates.
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# The key is (scene_id, frame_id), e.g. ("0001", "0001").
FILE_TYPES = {
    "left": ("frame_left", re.compile(r"frame_left_(\d{4})\.png$", re.I)),
    "right": ("frame_right", re.compile(r"frame_right_(\d{4})\.png$", re.I)),
    "gt": ("disp1_left", re.compile(r"disp1_left_(\d{4})\.dsp5$", re.I)),
}
SCENE_PATTERN = re.compile(r"\d{4}$")


@dataclass
class StereoPair:
    scene: str
    frame: str
    left: np.ndarray  # BGR, uint8, resized
    right: np.ndarray  # BGR, uint8, resized
    gt: np.ndarray  # float32 disparity in the RESIZED image pixel units


class SpringDataset:
    """Find Spring left/right/GT files, even under separate extraction folders.

    Example accepted layout:
        dataset/train_frame_left/train/0001/frame_left/frame_left_0001.png
        dataset/train_frame_right/train/0001/frame_right/frame_right_0001.png
        dataset/train_disp1_left/train/0001/disp1_left/disp1_left_0001.dsp5
    """

    def __init__(self, root: Path | str):
        self.root = Path(root).expanduser().resolve()
        self.index: dict[str, dict[tuple[str, str], Path]] = {
            kind: {} for kind in FILE_TYPES
        }
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist:\n  {self.root}\n"
                "Pass --data followed by the path to the folder that contains "
                "the three extracted Spring folders."
            )
        self._index_files()

    def _index_files(self):
        for kind, (subfolder, filename_pattern) in FILE_TYPES.items():
            for directory in self.root.rglob(subfolder):
                if not directory.is_dir() or not SCENE_PATTERN.fullmatch(directory.parent.name):
                    continue
                scene = directory.parent.name
                for file in directory.iterdir():
                    if not file.is_file():
                        continue
                    match = filename_pattern.fullmatch(file.name)
                    if match is None:
                        continue
                    key = scene, match.group(1)
                    previous = self.index[kind].get(key)
                    if previous is not None:
                        raise ValueError(
                            f"Duplicate {kind} for {key}:\n  {previous}\n  {file}\n"
                            "Point DATA_DIR to only one extracted dataset copy."
                        )
                    self.index[kind][key] = file
            print(f"  {kind:>5}: {len(self.index[kind])} files")

        missing = [k for k in FILE_TYPES if not self.index[k]]
        if missing:
            raise FileNotFoundError(
                f"No extracted Spring files found for {missing} under:\n  {self.root}\n"
                "Expected e.g. .../train/0001/frame_left/frame_left_0001.png, "
                ".../frame_right/frame_right_0001.png, "
                ".../disp1_left/disp1_left_0001.dsp5. "
                "This version does NOT read ZIP archives."
            )

    def matched_keys(self) -> list[tuple[str, str]]:
        """Only scene/frame IDs present in ALL THREE inputs."""
        keys = set(self.index["left"])
        keys &= set(self.index["right"])
        keys &= set(self.index["gt"])
        return sorted(keys)

    @staticmethod
    def _load_bgr(path: Path) -> np.ndarray:
        # np.fromfile + imdecode also handles non-ASCII paths on all platforms.
        bgr = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Could not open PNG: {path}")
        return bgr

    @staticmethod
    def _load_gt(path: Path, native_shape: tuple[int, int]) -> np.ndarray:
        h, w = native_shape
        with h5py.File(path, "r") as h5:
            if "disparity" not in h5:
                raise ValueError(f"Missing HDF5 dataset 'disparity' in {path}; got {list(h5.keys())}")
            dsp = h5["disparity"]
            if dsp.shape == (2 * h, 2 * w):
                # Spring 4K GT has 1080p disparity *units*, so DO NOT /2 here.
                gt = np.asarray(dsp[::2, ::2], dtype=np.float32)
            elif dsp.shape == (h, w):
                gt = np.asarray(dsp[...], dtype=np.float32)
            else:
                raise ValueError(
                    f"Unexpected disparity shape {dsp.shape} vs RGB {(h, w)} for {path}"
                )
        return gt

    def load_pair(self, key: tuple[str, str], scale: float = 0.5) -> StereoPair:
        if not 0.1 <= scale <= 1.0:
            raise ValueError("IMAGE_SCALE must be between 0.1 and 1.0")
        left = self._load_bgr(self.index["left"][key])
        right = self._load_bgr(self.index["right"][key])
        if left.shape != right.shape:
            raise ValueError(f"Different left/right RGB shapes for {key}: {left.shape}, {right.shape}")
        h, w = left.shape[:2]
        gt = self._load_gt(self.index["gt"][key], (h, w))
        if scale != 1.0:
            new_w, new_h = max(1, round(scale * w)), max(1, round(scale * h))
            left = cv2.resize(left, (new_w, new_h), interpolation=cv2.INTER_AREA)
            right = cv2.resize(right, (new_w, new_h), interpolation=cv2.INTER_AREA)
            finite = np.isfinite(gt)
            safe_gt = np.where(finite, gt, 0.0)
            gt = cv2.resize(safe_gt, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            finite = cv2.resize(finite.astype(np.uint8), (new_w, new_h), interpolation=cv2.INTER_NEAREST).astype(bool)
            gt = gt.astype(np.float32) * (new_w / w)
            gt[~finite] = np.nan
        return StereoPair(scene=key[0], frame=key[1], left=left, right=right, gt=gt)


def get_common_roi(image_shape: tuple[int, int], num_disp: int, bm_block: int, sgbm_block: int) -> tuple[int, int, int, int]:
    """Conservative shared geometrically valid area for BM and SGBM.

    cv2.getValidDisparityROI is provided by OpenCV. It accounts for the
    disparity search range and the block matcher window. SAME area is used
    for BOTH algorithms, irrespective of their predicted invalid pixels.
    """
    height, width = image_shape
    if not hasattr(cv2, "getValidDisparityROI"):
        raise RuntimeError("OpenCV build lacks cv2.getValidDisparityROI")
    roi = cv2.getValidDisparityROI(
        (0, 0, width, height), (0, 0, width, height),
        0, num_disp, max(bm_block, sgbm_block),
    )
    x, y, w, h = map(int, roi)
    if w <= 0 or h <= 0:
        raise ValueError(
            f"No valid shared stereo ROI for {width}x{height} and "
            f"num_disp={num_disp}. Reduce MAX_DISPARITY or increase IMAGE_SCALE."
        )
    return x, y, w, h


def roi_as_mask(image_shape: tuple[int, int], roi: tuple[int, int, int, int]) -> np.ndarray:
    height, width = image_shape
    x, y, w, h = roi
    mask = np.zeros((height, width), dtype=bool)
    mask[y:y+h, x:x+w] = True
    return mask


def evaluate_disparity(
    prediction: np.ndarray, gt: np.ndarray, num_disp: int, roi_mask: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Primary EPE/Bad3/Coverage are computed on the SAME geometric ROI.

    Full-image failure statistics are separately reported for transparency.
    Invalid predictions INSIDE the ROI still count as Bad-3 failures.
    """
    if prediction.shape != gt.shape or roi_mask.shape != gt.shape:
        raise ValueError("Prediction, GT and ROI must have the same dimensions")
    full_gt = np.isfinite(gt) & (gt > 0)
    region_gt = full_gt & roi_mask
    full_count = int(full_gt.sum())
    n = int(region_gt.sum())
    if n == 0:
        raise ValueError("No positive finite ground-truth disparities inside the valid stereo ROI")
    valid_pred = np.isfinite(prediction) & (prediction >= 0)
    good_roi = region_gt & valid_pred
    good_full = full_gt & valid_pred
    error = np.abs(prediction - gt)
    roi_bad = region_gt & ((~valid_pred) | (error > 3))
    full_bad = full_gt & ((~valid_pred) | (error > 3))
    scores = {
        "ROI_EPE_valid_px": float(error[good_roi].mean()) if good_roi.any() else math.nan,
        "ROI_Bad3_pct": 100 * int(roi_bad.sum()) / n,
        "ROI_Coverage_pct": 100 * int(good_roi.sum()) / n,
        "ROI_GT_in_search_pct": 100 * int((region_gt & (gt < num_disp)).sum()) / n,
        "ROI_GT_pixels": n,
        "ROI_area_pct": 100 * float(roi_mask.mean()),
        "GT_excluded_by_ROI_pct": 100 * (full_count - n) / full_count,
        "Full_Bad3_pct": 100 * int(full_bad.sum()) / full_count,
        "Full_Coverage_pct": 100 * int(good_full.sum()) / full_count,
    }
    return scores, error, region_gt, good_roi


def _make_colormap(values: np.ndarray, valid_mask: np.ndarray, max_disp: float) -> np.ndarray:
    normalized = np.clip(np.nan_to_num(values, nan=0, posinf=max_disp) / max(1.0, max_disp), 0, 1)
    image_bgr = cv2.applyColorMap(np.uint8(np.rint(normalized * 255)), cv2.COLORMAP_TURBO)
    image_bgr[~valid_mask] = (30, 30, 30)
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def save_comparison(
    folder: Path, pair: StereoPair, predictions: dict, evaluations: dict,
    num_disp: int, save_numpy: bool, roi: tuple[int, int, int, int]
):
    """Show the evaluated ROI, not misleading red invalid geometry at the border.

    We ALSO save left_with_roi.png, showing the exact area excluded.
    Disparity predictions are NOT modified or inpainted.
    """
    folder.mkdir(parents=True, exist_ok=True)
    x, y, w, h = roi
    def region(arr):
        return arr[y:y+h, x:x+w]

    # Context: full left image with green outline around the assessed region.
    full_context = pair.left.copy()
    cv2.rectangle(full_context, (x, y), (x+w-1, y+h-1), (0, 255, 0), 2)
    cv2.imwrite(str(folder / "left_with_roi.png"), full_context)

    valid_gt = np.isfinite(region(pair.gt)) & (region(pair.gt) > 0)
    if not valid_gt.any():
        raise ValueError("No valid GT in the ROI")
    percentile = float(np.percentile(region(pair.gt)[valid_gt], 99))
    max_visual_disp = max(8.0, min(float(num_disp), 1.3 * percentile))
    names = list(predictions)
    figure, axes = plt.subplots(
        len(names) + 1, 3, figsize=(17, 3.55 * (len(names) + 1)),
        layout="constrained"
    )
    figure.suptitle(
        f"Spring | scene {pair.scene} | frame {pair.frame} | COMMON STEREO ROI "
        f"(x={x}..{x+w-1}, y={y}..{y+h-1})", fontsize=15
    )
    axes[0, 0].imshow(cv2.cvtColor(region(pair.left), cv2.COLOR_BGR2RGB))
    axes[0, 1].imshow(cv2.cvtColor(region(pair.right), cv2.COLOR_BGR2RGB))
    axes[0, 2].imshow(_make_colormap(region(pair.gt), valid_gt, max_visual_disp))
    for axis, label in zip(axes[0], ["Left (ROI)", "Right (same crop)", "Ground truth (ROI)"]):
        axis.set_title(label)

    for idx, method in enumerate(names, start=1):
        prediction, runtime = predictions[method]
        metrics, error, roi_gt_mask, good_roi = evaluations[method]
        pred_r = region(prediction)
        valid_r = np.isfinite(pred_r) & (pred_r >= 0)
        axes[idx, 0].imshow(_make_colormap(pred_r, valid_r, max_visual_disp))
        axes[idx, 0].set_title(f"{method} disparity ({runtime:.3f} s) | ROI only")
        err_r = np.clip(np.nan_to_num(region(error), nan=0, posinf=30), 0, 30)
        error_rgb = cv2.cvtColor(
            cv2.applyColorMap(np.uint8(err_r / 30 * 255), cv2.COLORMAP_INFERNO),
            cv2.COLOR_BGR2RGB,
        )
        error_rgb[~region(roi_gt_mask)] = (30, 30, 30)
        error_rgb[region(roi_gt_mask) & ~region(good_roi)] = (255, 0, 0)
        axes[idx, 1].imshow(error_rgb)
        axes[idx, 1].set_title("Absolute error in ROI (0-30 px; red=invalid)")
        axes[idx, 2].text(
            0.04, 0.96,
            f"ROI EPE (valid): {metrics['ROI_EPE_valid_px']:.3f} px\n\n"
            f"ROI Bad-3: {metrics['ROI_Bad3_pct']:.2f}%\n\n"
            f"ROI Coverage: {metrics['ROI_Coverage_pct']:.1f}%\n\n"
            f"GT in search (ROI): {metrics['ROI_GT_in_search_pct']:.1f}%\n\n"
            f"Full-frame Bad-3: {metrics['Full_Bad3_pct']:.1f}%",
            transform=axes[idx, 2].transAxes, va="top", fontsize=12,
        )
    for axis in axes.flat:
        axis.axis("off")
    figure.supxlabel(
        f"Outside ROI intentionally excluded from main metrics: "
        f"{100*(1-w*h/(pair.left.shape[0]*pair.left.shape[1])):.1f}% of image area. "
        "No pixels were filled; invalid predictions INSIDE ROI count toward Bad-3. "
        "See left_with_roi.png for full-image context.", fontsize=9
    )
    figure.savefig(folder / "comparison.png", dpi=115, bbox_inches="tight")
    plt.close(figure)
    if save_numpy:
        np.save(folder / "ground_truth_disparity.npy", pair.gt)
        for method, (prediction, _) in predictions.items():
            np.save(folder / f"{method.lower()}_disparity.npy", prediction)



class StereoExperiment:
    """A reusable experiment: run selected classical models on ONE stereo pair."""

    SUPPORTED = ("StereoBM", "StereoSGBM")

    def __init__(self, methods=("StereoBM", "StereoSGBM"), num_disparities=256,
                 bm_block=15, sgbm_block=5):
        for method in methods:
            if method not in self.SUPPORTED:
                raise ValueError(f"Unknown method {method!r}, choose from {self.SUPPORTED}")
        if not methods or len(set(methods)) != len(methods):
            raise ValueError("Select one or more different methods")
        if num_disparities < 16 or num_disparities % 16 != 0:
            raise ValueError("MAX_DISPARITY must be an integer multiple of 16, >= 16")
        if bm_block < 5 or bm_block > 255 or bm_block % 2 == 0:
            raise ValueError("BM_BLOCK must be an odd integer between 5 and 255")
        if sgbm_block < 1 or sgbm_block % 2 == 0:
            raise ValueError("SGBM_BLOCK must be a positive odd integer")
        self.methods = tuple(methods)
        self.num_disparities = num_disparities
        self.bm_block = bm_block
        self.sgbm_block = sgbm_block

    def predict(self, pair: StereoPair) -> dict[str, tuple[np.ndarray, float]]:
        gray_l = cv2.cvtColor(pair.left, cv2.COLOR_BGR2GRAY)
        gray_r = cv2.cvtColor(pair.right, cv2.COLOR_BGR2GRAY)
        h, w = gray_l.shape
        if self.num_disparities >= w - 16:
            raise ValueError(
                f"MAX_DISPARITY={self.num_disparities} is too large for image width={w}; "
                "decrease MAX_DISPARITY or increase IMAGE_SCALE"
            )
        if self.bm_block >= min(h, w):
            raise ValueError("BM block does not fit in the image")
        result = {}
        for method in self.methods:
            if method == "StereoBM":
                model = cv2.StereoBM_create(numDisparities=self.num_disparities, blockSize=self.bm_block)
                model.setMinDisparity(0)
                model.setTextureThreshold(10)
                model.setUniquenessRatio(5)
                model.setSpeckleWindowSize(0)
            elif method == "StereoSGBM":
                block = self.sgbm_block
                model = cv2.StereoSGBM_create(
                    minDisparity=0, numDisparities=self.num_disparities, blockSize=block,
                    P1=8 * block ** 2, P2=32 * block ** 2,
                    disp12MaxDiff=1, uniquenessRatio=10, speckleWindowSize=0,
                    speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
                )
            else:
                raise AssertionError(f"Unexpected method: {method}")
            start = time.perf_counter()
            pred = model.compute(gray_l, gray_r).astype(np.float32) / 16.0
            runtime = time.perf_counter() - start
            result[method] = pred, runtime
        return result

    def common_roi(self, pair: StereoPair) -> tuple[int, int, int, int]:
        return get_common_roi(
            pair.left.shape[:2], self.num_disparities,
            self.bm_block, self.sgbm_block
        )

    def evaluate(self, pair: StereoPair, predictions: dict, roi: tuple[int, int, int, int]) -> dict:
        mask = roi_as_mask(pair.left.shape[:2], roi)
        return {
            name: evaluate_disparity(pred, pair.gt, self.num_disparities, mask)
            for name, (pred, _) in predictions.items()
        }
