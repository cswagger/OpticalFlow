#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Plot motion from optical-flow tracks or a 1D series using original smoothing logic.
Labels:
  - MAX: smaller, pretty arrow callout near the max frame
  - MIN: smaller, pretty arrow callout near the min frame
  - MEAN: large value in the top-left (for LLM visibility)
Lines + axes only (no markers/legend/grid).
"""
from __future__ import annotations
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt


# ===== Smoothing (exactly as in your original) =====
def moving_average_1d(x: np.ndarray, win: int) -> np.ndarray:
    """Odd-length box filter; reflect edges."""
    if win <= 1:
        return x.astype(np.float32, copy=True)
    win = int(win + (win % 2 == 0))  # make odd
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(xp, ker, mode="valid").astype(np.float32)


# ===== Motion series from tracks (same aggregation paths) =====
def motion_series_from_tracks(tracks: np.ndarray, agg: str = "median") -> np.ndarray:
    """
    tracks: (T, K, 2)
    returns m: (T,) motion per frame (first frame duplicated so length matches T)
    """
    disp = np.diff(tracks, axis=0)                 # (T-1, K, 2)
    step = np.linalg.norm(disp, axis=2)            # (T-1, K)
    if agg == "sum":
        s = step.sum(axis=1)
    elif agg == "mean":
        s = step.mean(axis=1)
    else:  # 'median'
        s = np.median(step, axis=1)
    first = s[0] if s.size else 0.0                # duplicate first value so len = T
    return np.concatenate([[first], s]).astype(np.float32)


# ===== I/O =====
def load_series(path: str, agg: str) -> np.ndarray:
    """
    Load either:
      - NPY with shape (T,K,2) -> compute motion series with `agg`
      - NPY with shape (T,)    -> use as-is
      - CSV/TXT first numeric column -> use as 1D series
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)

    if p.suffix.lower() == ".npy":
        arr = np.load(p, allow_pickle=False)
        if arr.ndim == 3 and arr.shape[-1] == 2:
            return motion_series_from_tracks(arr.astype(np.float32), agg=agg)
        if arr.ndim == 1:
            return arr.astype(np.float32)
        raise ValueError(f"{path} must be 1D or (T,K,2), got shape {arr.shape}")

    # CSV/TXT: first numeric column
    vals = []
    with open(p, "r", newline="") as f:
        rd = csv.reader(f)
        for row in rd:
            if not row:
                continue
            try:
                vals.append(float(row[0]))
            except ValueError:
                continue
    if not vals:
        raise ValueError(f"No numeric data found in {path}")
    return np.asarray(vals, dtype=np.float32)


# ===== Plotting (clean: only lines + axes + labels) =====
def plot_clean(m_raw: np.ndarray | None,
               m_smooth: np.ndarray | None,
               mode: str,
               out_png: str | None,
               figsize=(12, 4),
               dpi: int = 160,
               mean_fontsize: int = 28,
               max_fontsize: int = 18,
               value_fmt: str = "%.3f"):
    assert mode in {"raw", "smooth", "both"}
    fig, ax = plt.subplots(figsize=figsize)

    # draw series
    if mode in {"raw", "both"} and m_raw is not None:
        ax.plot(np.arange(len(m_raw)), m_raw, alpha=0.25, linewidth=2.0)  # faint raw
    if mode in {"smooth", "both"} and m_smooth is not None:
        ax.plot(np.arange(len(m_smooth)), m_smooth, linewidth=2.2)        # solid smooth

    ax.set_xlabel("frame")
    ax.set_ylabel("overall motion")

    # choose series to label: prefer smoothed if visible, else raw
    y = m_smooth if (mode in {"smooth", "both"} and m_smooth is not None) else m_raw
    if y is not None and y.size > 0:
        x = np.arange(len(y))

        # --- MAX label: smaller, pretty arrow callout ---
        i_max = int(np.argmax(y))
        y_max = float(y[i_max])
        ax.annotate(
            f"MAX {value_fmt % y_max}",
            xy=(i_max, y_max),
            xycoords="data",
            xytext=(0, 16),                # 16 px above
            textcoords="offset points",
            ha="center", va="bottom",
            fontsize=max_fontsize,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9, edgecolor="#444", linewidth=0.6),
            arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#444", shrinkA=0, shrinkB=2, relpos=(0.5, 0.0)),
            clip_on=False,
        )

        # --- MIN label: smaller, pretty arrow callout (below the point) ---
        i_min = int(np.argmin(y))
        y_min = float(y[i_min])
        ax.annotate(
            f"MIN {value_fmt % y_min}",
            xy=(i_min, y_min),
            xycoords="data",
            xytext=(0, -18),               # 18 px below
            textcoords="offset points",
            ha="center", va="top",
            fontsize=max_fontsize,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9, edgecolor="#444", linewidth=0.6),
            arrowprops=dict(arrowstyle="-|>", lw=1.0, color="#444", shrinkA=0, shrinkB=2, relpos=(0.5, 1.0)),
            clip_on=False,
        )

    # keep it clean
    fig.subplots_adjust(right=0.98, left=0.08, top=0.92, bottom=0.12)

    if out_png:
        fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()


# ===== CLI =====
def main():
    ap = argparse.ArgumentParser("Plot motion with original smoothing; pretty MAX/MIN + big MEAN labels")
    ap.add_argument("--input", required=True, type=str,
                    help="Path to .npy (1D or T,K,2) or .csv/.txt (1D).")
    ap.add_argument("--agg", choices=["median", "mean", "sum"], default="median",
                    help="Aggregation for tracks -> 1D motion series.")
    ap.add_argument("--mode", choices=["raw", "smooth", "both"], default="smooth",
                    help="Which series to draw.")
    ap.add_argument("--smooth_win", type=int, default=7,
                    help="Odd window length for smoothing (used if mode != raw).")
    ap.add_argument("--out", type=str, default="", help="Output PNG path (show window if empty).")
    ap.add_argument("--dpi", type=int, default=160, help="Output image DPI.")
    ap.add_argument("--mean_fontsize", type=int, default=28, help="Font size for MEAN label.")
    ap.add_argument("--max_fontsize", type=int, default=18, help="Font size for MAX/MIN labels (smaller).")
    ap.add_argument("--value_fmt", type=str, default="%.3f", help="Printf-style format for values, e.g. %.2f")
    args = ap.parse_args()

    m_raw = load_series(args.input, agg=args.agg)
    m_smooth = None if args.mode == "raw" else moving_average_1d(m_raw, args.smooth_win)

    plot_clean(
        m_raw=m_raw if args.mode in {"raw", "both"} else None,
        m_smooth=m_smooth if args.mode in {"smooth", "both"} else None,
        mode=args.mode,
        out_png=(args.out or None),
        dpi=args.dpi,
        mean_fontsize=args.mean_fontsize,
        max_fontsize=args.max_fontsize,
        value_fmt=args.value_fmt,
    )

if __name__ == "__main__":
    main()
