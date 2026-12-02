"""Simple local stereo matchers implemented from scratch (NumPy + OpenCV box filters).

All methods follow the classical lecture recipe:
    1. matching cost per pixel and disparity   (SAD / SSD / ZNCC / Census-Hamming)
    2. cost aggregation over a square window   (box filter of size `window`)
    3. winner-take-all disparity selection     (argmin over d)
    4. optional parabola sub-pixel refinement

The full cost volume is never stored: we sweep d = 0..max_disp-1 and keep a
running minimum, so memory stays at a few image-sized arrays.

Disparity convention (rectified pair): left pixel (x, y) matches right pixel
(x - d, y). Pixels with x < d have no partner and get infinite cost.
"""
from __future__ import annotations

import numpy as np
import cv2

METHODS = ("SAD", "SSD", "ZNCC", "Census")
CENSUS_WINDOW = 7  # 7x7 census -> 48 bits, fits into uint64


def _shift_right_image(img: np.ndarray, d: int, fill: float = 0.0) -> np.ndarray:
    """Return R_d with R_d[y, x] = R[y, x - d]."""
    if d == 0:
        return img
    out = np.full_like(img, fill)
    out[:, d:] = img[:, :-d]
    return out


def _box(img: np.ndarray, window: int) -> np.ndarray:
    return cv2.boxFilter(img, ddepth=-1, ksize=(window, window),
                         normalize=True, borderType=cv2.BORDER_REFLECT)


def census_transform(gray: np.ndarray, window: int = CENSUS_WINDOW) -> np.ndarray:
    """Bit string: 1 where a neighbour is darker than the centre pixel."""
    r = window // 2
    h, w = gray.shape
    padded = cv2.copyMakeBorder(gray, r, r, r, r, cv2.BORDER_REFLECT)
    code = np.zeros((h, w), dtype=np.uint64)
    for dy in range(window):
        for dx in range(window):
            if dy == r and dx == r:
                continue
            neighbour = padded[dy:dy + h, dx:dx + w]
            code = (code << np.uint64(1)) | (neighbour < gray).astype(np.uint64)
    return code


def compute_disparity(left_gray: np.ndarray, right_gray: np.ndarray, method: str,
                      window: int, max_disp: int, subpixel: bool = True) -> np.ndarray:
    """Winner-take-all local stereo. Returns float32 disparity (NaN = no estimate)."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method}")
    L = left_gray.astype(np.float32)
    R = right_gray.astype(np.float32)
    h, w = L.shape
    cols = np.arange(w)[None, :]

    if method == "ZNCC":
        mean_l = _box(L, window)
        std_l = np.sqrt(np.maximum(_box(L * L, window) - mean_l ** 2, 0)) + 1e-3
        mean_r = _box(R, window)
        std_r = np.sqrt(np.maximum(_box(R * R, window) - mean_r ** 2, 0)) + 1e-3
    elif method == "Census":
        cen_l = census_transform(left_gray)
        cen_r = census_transform(right_gray)

    best = np.full((h, w), np.inf, np.float32)
    best_d = np.zeros((h, w), np.int32)
    c_minus = np.full((h, w), np.inf, np.float32)  # cost at best_d - 1
    c_plus = np.full((h, w), np.inf, np.float32)   # cost at best_d + 1
    prev = np.full((h, w), np.inf, np.float32)

    for d in range(max_disp):
        if method == "SAD":
            cost = _box(np.abs(L - _shift_right_image(R, d)), window)
        elif method == "SSD":
            diff = L - _shift_right_image(R, d)
            cost = _box(diff * diff, window)
        elif method == "ZNCC":
            cross = _box(L * _shift_right_image(R, d), window)
            m_r = _shift_right_image(mean_r, d)
            s_r = _shift_right_image(std_r, d, fill=1.0)
            ncc = (cross - mean_l * m_r) / (std_l * s_r)
            cost = 1.0 - ncc
        else:  # Census + Hamming distance, aggregated with box filter
            ham = np.bitwise_count(cen_l ^ _shift_right_image(cen_r, d)).astype(np.float32)
            cost = _box(ham, window)
        cost = cost.astype(np.float32, copy=False)
        cost[:, :d] = np.inf  # no partner in the right image

        # neighbour bookkeeping for parabola refinement
        just_won = best_d == d - 1
        c_plus[just_won] = cost[just_won]
        better = cost < best
        best[better] = cost[better]
        best_d[better] = d
        c_minus[better] = prev[better]
        c_plus[better] = np.inf
        prev = cost

    disp = best_d.astype(np.float32)
    if subpixel:
        ok = np.isfinite(c_minus) & np.isfinite(c_plus)
        denom = c_minus - 2 * best + c_plus
        ok &= denom > 1e-6
        offset = np.zeros_like(disp)
        offset[ok] = 0.5 * (c_minus[ok] - c_plus[ok]) / denom[ok]
        disp += np.clip(offset, -0.5, 0.5)
    disp[~np.isfinite(best)] = np.nan
    return disp
