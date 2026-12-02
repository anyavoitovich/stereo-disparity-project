#!/usr/bin/env python3
"""Build the 4-page PDF report for a window-sweep run.

    python experiments/simple_methods/make_report.py --name simple_methods_window_sweep

Reads  results/<name>/summary_overall.csv, run_config.json, examples/*.npz
Writes reports/<name>.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

# ---------------------------------------------------------------- design tokens
PAPER, INK, MUTED, RULE = "#F6F3EE", "#16161D", "#6B6B76", "#D9D4CB"
NIGHT, NIGHT_MUTED = "#12131A", "#9A9AA8"
ACCENT = "#FF4D2E"            # vermilion highlight
COLORS = {                    # fixed categorical order: colour follows the method
    "SAD": "#257de0", "SSD": "#f47230", "ZNCC": "#00b894", "Census": "#f2a600",
    "OpenCV-BM": "#ee7fac", "OpenCV-SGBM": "#008a17", "RAFT-Stereo": "#6a4ce2",
}
MARKERS = {"SAD": "o", "SSD": "s", "ZNCC": "^", "Census": "D",
           "OpenCV-BM": "v", "OpenCV-SGBM": "P", "RAFT-Stereo": "*"}
ORDER = list(COLORS)
SIMPLE = ("SAD", "SSD", "ZNCC", "Census")
PAGE = (11.69, 8.27)          # A4 landscape


def _font(*candidates):
    available = {f.name for f in font_manager.fontManager.ttflist}
    return next((c for c in candidates if c in available), "DejaVu Sans")


HEAD = _font("Franklin Gothic Demi Cond", "Arial Narrow", "Helvetica Neue")
BODY = _font("Segoe UI", "Helvetica Neue", "Arial")
NUM = _font("Century Gothic", "Franklin Gothic Medium", "Helvetica Neue")

plt.rcParams.update({
    "font.family": BODY, "font.size": 9.5, "pdf.fonttype": 42,
    "axes.facecolor": PAPER, "figure.facecolor": PAPER, "savefig.facecolor": PAPER,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": RULE,
    "grid.linewidth": 0.7, "axes.axisbelow": True, "legend.frameon": False,
})


# ---------------------------------------------------------------- data helpers
def load_summary(folder: Path):
    with open(folder / "summary_overall.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["window"] = int(r["window"])
        for k, v in list(r.items()):
            if k not in ("method", "window"):
                r[k] = float(v) if v not in ("", "nan") else float("nan")
    groups = {}
    for r in rows:
        groups.setdefault(r["method"], []).append(r)
    for rs in groups.values():
        rs.sort(key=lambda r: r["window"])
    return {m: groups[m] for m in ORDER if m in groups}


def turbo_rgb(disp, vmax):
    d = np.nan_to_num(np.asarray(disp, np.float32), nan=-1)
    rgb = plt.get_cmap("turbo")(np.clip(d / vmax, 0, 1))[..., :3]
    rgb[d < 0] = (0.19, 0.19, 0.21)
    return rgb


def window_cost(lg, rg, y, x, window, max_disp):
    r = window // 2
    a = lg[y - r:y + r + 1, x - r:x + r + 1].astype(np.float32)
    costs = np.full(max_disp, np.nan, np.float32)
    for d in range(max_disp):
        if x - d - r < 0:
            break
        b = rg[y - r:y + r + 1, x - d - r:x - d + r + 1].astype(np.float32)
        costs[d] = np.abs(a - b).mean()
    return costs


# ---------------------------------------------------------------- page furniture
def furniture(fig, page, total, dark=False):
    c = NIGHT_MUTED if dark else MUTED
    fig.text(0.045, 0.955, "IBCC  ·  STEREO DISPARITY  ·  WINDOW-SIZE STUDY", fontsize=7.5,
             color=c, family=NUM)
    fig.text(0.955, 0.04, f"{page:02d} / {total:02d}", fontsize=9, color=c, family=NUM, ha="right")
    if not dark:
        fig.add_artist(plt.Line2D([0.045, 0.955], [0.935, 0.935], color=RULE, lw=0.8))


def headline(fig, x, y, text, size=30, color=INK, **kw):
    return fig.text(x, y, text, family=HEAD, fontsize=size, color=color, va="top", **kw)


def stat_tile(fig, x, y, w, h, big, label, sub, dark=False, accent=False):
    face = "#1D1F29" if dark else "#FFFFFF"
    fig.add_artist(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012",
                                  transform=fig.transFigure, facecolor=face, edgecolor="none"))
    fig.add_artist(Rectangle((x, y), 0.004, h, transform=fig.transFigure,
                             facecolor=ACCENT if accent else (NIGHT_MUTED if dark else RULE)))
    tc = "#FFFFFF" if dark else INK
    fig.text(x + 0.018, y + h - 0.025, label.upper(), fontsize=7, color=NIGHT_MUTED if dark else MUTED,
             family=NUM, va="top")
    fig.text(x + 0.018, y + h * 0.42, big, fontsize=26, color=ACCENT if accent else tc,
             family=NUM, va="center")
    fig.text(x + 0.018, y + 0.022, sub, fontsize=8, color=NIGHT_MUTED if dark else MUTED, va="bottom")


# ---------------------------------------------------------------- pages
def page_cover(pdf, cfg, groups, best, example, total):
    fig = plt.figure(figsize=PAGE, facecolor=NIGHT)
    furniture(fig, 1, total, dark=True)

    # hero: left image diagonally revealing its ground-truth disparity
    if example is not None:
        x0, y0, rw, rh = example["roi"]
        crop = (slice(y0, y0 + rh), slice(x0, x0 + rw))
        rgb = example["left"][crop].astype(np.float32) / 255
        gt = example["gt"].astype(np.float32)[crop]
        vmax = float(np.nanpercentile(gt[gt > 0], 99)) * 1.15
        disp = turbo_rgb(gt, vmax)
        hh, ww = gt.shape
        yy, xx = np.mgrid[0:hh, 0:ww]
        mask = (xx / ww) + (1 - yy / hh) * 0.6 > 0.95
        hero = np.where(mask[..., None], disp, rgb)
        aw = 0.50
        ah = aw * PAGE[0] / PAGE[1] * hh / ww   # keep the true aspect ratio
        ax = fig.add_axes([0.47, 0.86 - ah, aw, ah])
        ax.imshow(hero)
        ax.axis("off")
        fig.text(0.47, 0.835 - ah, "left camera image  →  ground-truth disparity (near = warm, far = cool)",
                 fontsize=7.5, color=NIGHT_MUTED, family=NUM)

    headline(fig, 0.045, 0.86, "How big\nshould the\nwindow be?", size=50, color="#FFFFFF",
             linespacing=0.95)
    fig.text(0.047, 0.50, f"Simple stereo matchers vs. OpenCV on the {cfg.get('dataset_name', 'Spring')}\ndataset, swept over "
             f"{len(cfg['windows'])} window sizes ({cfg['windows'][0]}–{cfg['windows'][-1]} px).",
             fontsize=12, color=NIGHT_MUTED, va="top", linespacing=1.4)
    fig.add_artist(Rectangle((0.047, 0.36), 0.06, 0.006, transform=fig.transFigure, facecolor=ACCENT))
    fig.text(0.047, 0.335, "Imaging Beyond Consumer Cameras  ·  course project", fontsize=8.5,
             color=NIGHT_MUTED, va="top", family=NUM)

    n_pairs = len(cfg["selected_pairs"])
    n_scenes = len({s for s, _ in cfg["selected_pairs"]})
    top = min(best.values(), key=lambda r: r["Bad3_pct"])
    top_simple = min((best[m] for m in SIMPLE if m in best), key=lambda r: r["Bad3_pct"])
    tiles = [
        (f"{n_pairs}", "stereo pairs", f"{n_scenes} {cfg.get('dataset_name', 'Spring')} scenes", False),
        (f"{top['Bad3_pct']:.1f}%", "best bad-3 rate", f"{top['method']}" + (f" · {top['window']}×{top['window']}" if top["window"] else ""), True),
        (f"{top_simple['Bad3_pct']:.1f}%", "best from-scratch", f"{top_simple['method']} · {top_simple['window']}×{top_simple['window']}", False),
    ]
    for i, (big, label, sub, acc) in enumerate(tiles):
        stat_tile(fig, 0.045 + i * 0.137, 0.09, 0.127, 0.17, big, label, sub, dark=True, accent=acc)
    pdf.savefig(fig, facecolor=NIGHT)
    plt.close(fig)


def page_window(pdf, cfg, example, total):
    fig = plt.figure(figsize=PAGE)
    furniture(fig, 2, total)
    headline(fig, 0.045, 0.905, "What is a window?", size=30)
    fig.text(0.045, 0.835, "THE SIZE OF THE PATCH WE COMPARE", fontsize=8, color=ACCENT, family=NUM)

    body = (
        "One pixel is just one brightness value, and many pixels on the same\n"
        "row look alike. So instead of matching single pixels, every method\n"
        "compares a small square patch around the pixel — the window.\n\n"
        "The patch from the left image slides along the same row of the right\n"
        "image. For every shift d we score how different the two patches are\n"
        "(SAD, SSD, ZNCC or Census). The shift with the lowest cost wins:\n"
        "that is the pixel's disparity."
    )
    fig.text(0.045, 0.80, body, fontsize=10, va="top", linespacing=1.5)

    # trade-off mini table
    rows = [("", "small  (3×3)", "large  (21×21)"),
            ("information", "little — easily fooled", "a lot — reliable"),
            ("plain walls / sky", "noisy, wrong matches", "much better"),
            ("object edges", "sharp", "blurred, 'bleeding'"),
            ("fine detail", "kept", "smoothed away")]
    y = 0.47
    for i, (a, b, c) in enumerate(rows):
        weight = "bold" if i == 0 else "normal"
        fig.text(0.045, y, a, fontsize=9, color=MUTED, family=NUM)
        fig.text(0.175, y, b, fontsize=9, weight=weight)
        fig.text(0.315, y, c, fontsize=9, weight=weight)
        if i == 0:
            fig.add_artist(plt.Line2D([0.045, 0.44], [y - 0.012, y - 0.012], color=INK, lw=0.8))
        y -= 0.042
    fig.text(0.045, y - 0.01, "→  the experiment looks for the sweet spot of each method.",
             fontsize=9.5, color=ACCENT, va="top")

    # diagram: patch sliding along the right-image row
    ax = fig.add_axes([0.50, 0.53, 0.46, 0.34])
    ax.set_xlim(0, 30); ax.set_ylim(0, 12); ax.axis("off")
    for row_y, label in ((7.5, "left image row"), (1.5, "right image row")):
        for i in range(30):
            ax.add_patch(Rectangle((i, row_y), 1, 3, facecolor="#ECE7DF", edgecolor=PAPER, lw=1.2))
        ax.text(0, row_y + 3.5, label.upper(), fontsize=7, color=MUTED, family=NUM)
    ax.add_patch(Rectangle((19, 7.5), 3, 3, facecolor="none", edgecolor=ACCENT, lw=2.4))
    ax.add_patch(Rectangle((20, 8.5), 1, 1, facecolor=ACCENT))
    for k, d in enumerate((0, 3, 6)):
        alpha = 1.0 if d == 6 else 0.35
        ax.add_patch(Rectangle((19 - d, 1.5), 3, 3, facecolor="none", edgecolor=INK, lw=1.6,
                               alpha=alpha, linestyle="-" if d == 6 else "--"))
        ax.text(20.5 - d, 0.4, f"d={d}", ha="center", fontsize=8, color=INK, alpha=alpha, family=NUM)
    ax.add_patch(FancyArrowPatch((20.5, 7.3), (14.5, 4.7), arrowstyle="-|>", mutation_scale=12,
                                 color=ACCENT, lw=1.4, connectionstyle="arc3,rad=0.25"))
    ax.text(23, 9, "window\n(here 3×3)", fontsize=8, color=ACCENT, va="center")

    # real cost curve from one Spring pixel: w=3 vs w=21
    if example is not None and "left_gray" in example:
        lg, rg = example["left_gray"], example["right_gray"]
        gt = example["gt"].astype(np.float32)
        p3, p21 = example.get("SAD|3"), example.get("SAD|21")
        x0, y0, rw, rh = example["roi"]
        pick = None
        if p3 is not None and p21 is not None:
            p3, p21 = p3.astype(np.float32), p21.astype(np.float32)
            cand = np.zeros_like(gt, bool)
            cand[y0 + 12:y0 + rh - 12, x0 + 12:x0 + rw - 12] = True
            cand &= np.isfinite(gt) & (gt > 2)
            cand &= (np.abs(p3 - gt) > 8) & (np.abs(p21 - gt) < 0.7)
            ys, xs = np.nonzero(cand)
            if len(ys):
                i = len(ys) // 2
                pick = (ys[i], xs[i])
        if pick is not None:
            yv, xv = pick
            md = int(cfg["max_disp"])
            ax2 = fig.add_axes([0.53, 0.12, 0.42, 0.32])
            for w, col, lab in ((3, MUTED, "3×3 window"), (21, ACCENT, "21×21 window")):
                c = window_cost(lg, rg, yv, xv, w, md)
                cn = (c - np.nanmin(c)) / (np.nanmax(c) - np.nanmin(c) + 1e-9)
                ax2.plot(np.arange(md), cn, color=col, lw=2 if w == 21 else 1.3, label=lab)
                dm = int(np.nanargmin(c))
                ax2.plot([dm], [cn[dm]], "o", ms=8, color=col, mec=PAPER, mew=2)
            ax2.axvline(gt[yv, xv], color=INK, lw=1, ls=":")
            ax2.text(gt[yv, xv] + 2, 1.02, f"true d = {gt[yv, xv]:.1f}", fontsize=8, family=NUM)
            ax2.set_xlim(0, md); ax2.set_ylim(-0.05, 1.12)
            ax2.set_xlabel("candidate shift d (px)")
            ax2.set_ylabel("matching cost (normalised)")
            ax2.legend(loc="lower right", fontsize=8)
            ax2.set_title(f"One real {cfg.get('dataset_name', 'Spring')} pixel: the small window picks a wrong minimum (dot),\n"
                          "the large window finds the true disparity.", loc="left", fontsize=9, color=INK)
    pdf.savefig(fig)
    plt.close(fig)


def page_results(pdf, cfg, groups, best, total):
    fig = plt.figure(figsize=PAGE)
    furniture(fig, 3, total)
    headline(fig, 0.045, 0.905, "Bigger windows help — up to a point", size=28)
    raft = groups.get("RAFT-Stereo", [None])[0]

    ax = fig.add_axes([0.06, 0.12, 0.50, 0.66])
    end_labels = []
    for m, rs in groups.items():
        if m == "RAFT-Stereo":
            continue
        ws = [r["window"] for r in rs]
        vs = [r["Bad3_pct"] for r in rs]
        ax.plot(ws, vs, color=COLORS[m], marker=MARKERS[m], ms=6, lw=2, label=m)
        b = best[m]
        ax.plot([b["window"]], [b["Bad3_pct"]], "o", ms=15, mfc="none", mec=COLORS[m], mew=1.5)
        end_labels.append([vs[-1], m, ws[-1]])
    if raft is not None:
        ax.axhline(raft["Bad3_pct"], color=COLORS["RAFT-Stereo"], lw=2, ls="--", label="RAFT-Stereo")
    _spread_labels(ax, end_labels)
    ax.set_xticks(cfg["windows"])
    ax.set_xlim(min(cfg["windows"]) - 1, max(cfg["windows"]) + 4.5)
    ax.set_xlabel("window size (px)")
    ax.set_ylabel("bad-3 pixel rate (%)  ·  lower is better")
    ax.set_title("Bad-3 vs window size  (ring = best window per method)", loc="left", fontsize=10)
    ax.legend(loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.1))

    # right column: low-texture penalty
    ax2 = fig.add_axes([0.66, 0.53, 0.30, 0.27])
    ms = list(best)
    y = np.arange(len(ms))[::-1]
    tex = [best[m]["Textured_Bad3_pct"] for m in ms]
    low = [best[m]["LowTex_Bad3_pct"] for m in ms]
    for yi, t, l, m in zip(y, tex, low, ms):
        ax2.plot([t, l], [yi, yi], color=RULE, lw=3, solid_capstyle="round", zorder=1)
    ax2.scatter(tex, y, s=45, color="#9cc3ef", zorder=2, label="textured", edgecolor=PAPER, lw=1.5)
    ax2.scatter(low, y, s=45, color=ACCENT, zorder=3, label="low texture", edgecolor=PAPER, lw=1.5)
    ax2.set_yticks(y, ms, fontsize=8)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("bad-3 (%) at best window", fontsize=8)
    ax2.set_title("Plain surfaces are the hard part", loc="left", fontsize=10)
    ax2.legend(fontsize=7.5, loc="lower right")

    # right column: runtime
    ax3 = fig.add_axes([0.66, 0.12, 0.30, 0.27])
    rt = [best[m]["runtime_sec"] for m in ms]
    ax3.barh(y, rt, color=[COLORS[m] for m in ms], height=0.6)
    for yi, v in zip(y, rt):
        ax3.text(v * 1.15, yi, f"{v:.2f}s" if v >= 0.1 else f"{v*1000:.0f}ms", va="center",
                 fontsize=7.5, family=NUM)
    ax3.set_xscale("log")
    ax3.set_yticks(y, ms, fontsize=8)
    ax3.grid(axis="y", visible=False)
    ax3.set_xlabel("seconds per pair (log, single CPU thread)", fontsize=8)
    ax3.set_title("…and what it costs in time", loc="left", fontsize=10)
    ax3.set_xlim(right=max(rt) * 6)
    pdf.savefig(fig)
    plt.close(fig)


def page_gallery(pdf, cfg, groups, best, example, raft_pred, total):
    fig = plt.figure(figsize=PAGE)
    furniture(fig, 4, total)
    headline(fig, 0.045, 0.905, "What the maps look like", size=28)

    if example is not None:
        x0, y0, rw, rh = example["roi"]
        crop = (slice(y0, y0 + rh), slice(x0, x0 + rw))
        gt = example["gt"].astype(np.float32)
        vmax = float(np.nanpercentile(gt[crop][gt[crop] > 0], 99)) * 1.15
        panels = [("ground truth", turbo_rgb(gt[crop], vmax))]
        for w in (3, 21):
            if f"SAD|{w}" in example:
                panels.append((f"SAD · {w}×{w}", turbo_rgb(example[f"SAD|{w}"].astype(np.float32)[crop], vmax)))
        for m in best:
            if m == "RAFT-Stereo":
                if raft_pred is not None:
                    panels.append(("RAFT-Stereo", turbo_rgb(raft_pred.astype(np.float32)[crop], vmax)))
                continue
            k = f"{m}|{best[m]['window']}"
            if k in example and not (m == "SAD"):
                panels.append((f"{m} · {best[m]['window']}×{best[m]['window']}", turbo_rgb(example[k].astype(np.float32)[crop], vmax)))
        panels = panels[:8]
        cols = 4
        pw, gx, gy = 0.15, 0.008, 0.05
        ph = pw * PAGE[0] / PAGE[1] * rh / rw   # true aspect ratio
        for i, (title, img) in enumerate(panels):
            r, c = divmod(i, cols)
            ax = fig.add_axes([0.045 + c * (pw + gx), 0.80 - ph - r * (ph + gy), pw, ph])
            ax.imshow(img)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, fontsize=8.5, loc="left", family=NUM, color=INK)
        cap_y = 0.80 - 2 * ph - gy - 0.035
        fig.text(0.045, cap_y, "turbo colour map: warm = near, cool = far, dark grey = no prediction. "
                 "Methods shown at their best window.", fontsize=7.5, color=MUTED)

        # compact "best setting per method" table under the gallery
        cols_x = (0.045, 0.20, 0.29, 0.38, 0.47, 0.56)
        header = ("METHOD", "BEST WINDOW", "BAD-3", "EPE", "LOW-TEX BAD-3", "TIME / PAIR")
        ty = cap_y - 0.06
        for x, h in zip(cols_x, header):
            fig.text(x, ty, h, fontsize=7, color=MUTED, family=NUM)
        fig.add_artist(plt.Line2D([0.045, 0.64], [ty - 0.012, ty - 0.012], color=INK, lw=0.8))
        top_m = min(best, key=lambda m: best[m]["Bad3_pct"])
        for m in best:
            ty -= 0.034
            b = best[m]
            rt = b["runtime_sec"]
            vals = (m, f"{b['window']}×{b['window']}" if b["window"] else "—", f"{b['Bad3_pct']:.1f}%",
                    f"{b['EPE_px']:.2f} px", f"{b['LowTex_Bad3_pct']:.1f}%",
                    f"{rt:.2f} s" if rt >= 0.1 else f"{rt*1000:.0f} ms")
            fig.add_artist(Rectangle((0.038, ty - 0.004), 0.004, 0.018, transform=fig.transFigure,
                                     facecolor=COLORS[m]))
            for x, v in zip(cols_x, vals):
                fig.text(x, ty, v, fontsize=8.5, family=NUM,
                         color=ACCENT if (m == top_m and v == vals[2]) else INK)

    # takeaways
    top = min(best.values(), key=lambda r: r["Bad3_pct"])
    simple_best = {m: best[m] for m in SIMPLE if m in best}
    ts = min(simple_best.values(), key=lambda r: r["Bad3_pct"])
    small = {m: groups[m][0] for m in SIMPLE if m in groups}
    gain = np.mean([small[m]["Bad3_pct"] - simple_best[m]["Bad3_pct"] for m in small])
    lt_ratio = np.mean([best[m]["LowTex_Bad3_pct"] / max(best[m]["Textured_Bad3_pct"], 1e-6) for m in best])
    bests = sorted({simple_best[m]["window"] for m in simple_best})
    notes = [
        ("01", f"Window size matters. For the from-scratch matchers, moving from {cfg['windows'][0]}×{cfg['windows'][0]} "
               f"to the best window cuts bad-3 by {gain:.0f} points on average; best windows: "
               f"{', '.join(map(str, bests))} px."),
        ("02", f"Best simple matcher: {ts['method']} ({ts['window']}×{ts['window']}) with "
               f"{ts['Bad3_pct']:.1f}% bad-3 and {ts['EPE_px']:.2f} px EPE."),
        ("03", f"Best overall: {top['method']}" + (f" ({top['window']}×{top['window']})" if top["window"] else "")
               + f" — {top['Bad3_pct']:.1f}% bad-3. The smoothness term of SGBM lets it use small windows "
               "without the noise."),
        ("04", f"Low-texture pixels are about {lt_ratio:.1f}× more likely to be wrong than textured ones "
               "— the core problem the deep-learning comparison should target."),
    ]
    y = 0.80
    for num, txt in notes:
        fig.text(0.70, y, num, fontsize=20, color=ACCENT, family=NUM, va="top")
        fig.text(0.745, y - 0.004, _wrap(txt, 40), fontsize=9, va="top", linespacing=1.4)
        y -= 0.165
    pdf.savefig(fig)
    plt.close(fig)


def _spread_labels(ax, labels):
    """Direct end-of-line labels, nudged apart so they never overlap."""
    if not labels:
        return
    lo, hi = ax.get_ylim()
    gap = 0.04 * (hi - lo)
    labels.sort(key=lambda l: l[0])
    pos = [l[0] for l in labels]
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + gap)
    for (y, m, x), py in zip(labels, pos):
        ax.annotate(m, (x, y), xytext=(x + 0.9, py), textcoords="data", fontsize=8.5,
                    color=INK, va="center")


def _wrap(text, width):
    import textwrap
    return "\n".join(textwrap.wrap(text, width))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="simple_methods_window_sweep")
    args = p.parse_args()
    folder = REPO / "results" / args.name
    cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    groups = load_summary(folder)
    best = {m: min(rs, key=lambda r: r["Bad3_pct"]) for m, rs in groups.items()}
    examples = sorted((folder / "examples").glob("pred_*.npz"))
    example = dict(np.load(examples[0])) if examples else None
    raft_pred = None
    if examples:
        rf = examples[0].with_name(examples[0].name.replace("pred_", "raft_"))
        if rf.exists():
            raft_pred = np.load(rf)["pred"]

    out_dir = REPO / "reports"
    out_dir.mkdir(exist_ok=True)
    out_pdf = out_dir / f"{args.name}.pdf"
    total = 4
    with PdfPages(out_pdf) as pdf:
        page_cover(pdf, cfg, groups, best, example, total)
        page_window(pdf, cfg, example, total)
        page_results(pdf, cfg, groups, best, total)
        page_gallery(pdf, cfg, groups, best, example, raft_pred, total)
        meta = pdf.infodict()
        meta["Title"] = "How big should the window be? - Stereo disparity window-size study"
        meta["Subject"] = "IBCC stereo disparity project"
    print(f"PDF written: {out_pdf}")


if __name__ == "__main__":
    main()
