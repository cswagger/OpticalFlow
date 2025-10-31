#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Keyframe selection from optical-flow tracks with configurable selection priority
and clear plotting of peaks/valleys/shoulders (chosen + selected).

Priority-driven selection:
  --priority peaks,valleys,shoulders,start_end,midpoints
  Allowed tokens: peaks, valleys, shoulders, start_end, midpoints

Usage example:
python select_keyframes_and_save.py \
  --tracks_npy /path/to/0000_tracks.npy \
  --video /path/to/0000.mp4 \
  --frame_num 12 \
  --agg median --smooth_win 7 \
  --min_dist 8 \
  --min_prom_frac 0.02 \
  --num_peaks 2 --num_valleys 2 \
  --shoulder_rel 0.6 \
  --priority peaks,valleys,shoulders,start_end,midpoints \
  --save_dir /tmp/keyframes/0000 --annotate \
  --plot /tmp/keyframes/0000_plot.png
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import List, Tuple, Optional, Dict
import numpy as np
import subprocess
import shlex
import numpy as np
import cv2


# =========================
# Peak / Valley detection (with SciPy if available, else fallback)
# =========================
def _find_peaks_with_prominence(y: np.ndarray, distance: int = 1, prominence: float = 0.0):
    try:
        from scipy.signal import find_peaks, peak_prominences
        peaks, props = find_peaks(y, distance=max(1, distance), prominence=prominence)
        prom = props.get("prominences", None)
        if prom is None and peaks.size:
            prom = peak_prominences(y, peaks)[0]
        return peaks, (prom if prom is not None else np.array([], dtype=float))
    except Exception:
        # Fallback: crude local maxima; use height as a stand-in for prominence
        peaks = np.array(
            [i for i in range(1, len(y) - 1) if y[i] >= y[i - 1] and y[i] >= y[i + 1]],
            dtype=int,
        )
        prom = y[peaks] if peaks.size else np.array([], dtype=float)
        return peaks, prom


def _find_valleys_with_prominence(y: np.ndarray, distance: int = 1, prominence: float = 0.0):
    v, prom = _find_peaks_with_prominence(-y, distance=distance, prominence=prominence)
    return v, prom


# =========================
# Smoothing
# =========================
def moving_average_1d(x: np.ndarray, win: int) -> np.ndarray:
    """Odd-length box filter; reflect edges."""
    if win <= 1:
        return x.astype(np.float32, copy=True)
    win = int(win + (win % 2 == 0))  # make odd
    pad = win // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    ker = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(xp, ker, mode="valid").astype(np.float32)


# =========================
# Motion series from tracks
# =========================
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

    # Duplicate first value to get length T
    first = s[0] if s.size else 0.0
    return np.concatenate([[first], s]).astype(np.float32)


# =========================
# Utilities
# =========================
def _prom_thresh_from_frac(y: np.ndarray, frac: float) -> float:
    rng = float(y.max() - y.min())
    return max(0.0, float(frac) * rng)


def _enforce_min_dist(sel: List[int], cand: int, min_dist: int) -> bool:
    return all(abs(cand - j) >= min_dist for j in sel)


def _gap_midpoints_fill(sel_sorted: List[int], T: int, need_total: int, min_dist: int) -> List[int]:
    """Fill by largest gaps with a slight bias away from exact midpoints (for flat areas)."""
    sel = list(sel_sorted)
    while len(sel) < need_total:
        sel.sort()
        if len(sel) < 2:
            break
        gaps = [(sel[i], sel[i + 1], sel[i + 1] - sel[i]) for i in range(len(sel) - 1)]
        if not gaps:
            break
        L, R, _ = max(gaps, key=lambda g: g[2])
        # three candidates near the middle
        cands = [L + max(1, (R - L) // 3), L + max(1, 2 * (R - L) // 3), (L + R) // 2]
        for c in cands:
            c = int(c)
            if 0 <= c < T and _enforce_min_dist(sel, c, min_dist):
                sel.append(c)
                break
        else:
            break
    return sorted(sel)


def _nearest_valley(y: np.ndarray, i_peak: int, left: bool) -> Optional[float]:
    """Find the nearest valley value to the left or right of i_peak; None if not found."""
    if left:
        rng = range(i_peak - 1, 0, -1)
    else:
        rng = range(i_peak + 1, len(y) - 1)
    for i in rng:
        if y[i] <= y[i - 1] and y[i] <= y[i + 1]:
            return float(y[i])
    return None


def _shoulders_for_peak(y: np.ndarray, i_peak: int, rel: float = 0.6) -> Tuple[Optional[int], Optional[int]]:
    """
    Shoulders at a level between the local baseline and the peak.
    Baseline is min of nearest left/right valley (if exists), else side-wise min.
    """
    T = len(y)
    if i_peak <= 0 or i_peak >= T - 1:
        return None, None

    Lval = _nearest_valley(y, i_peak, left=True)
    Rval = _nearest_valley(y, i_peak, left=False)
    base_left = y[:i_peak].min() if i_peak > 0 else y.min()
    base_right = y[i_peak + 1 :].min() if i_peak + 1 < T else y.min()
    base = min(Lval if Lval is not None else base_left,
               Rval if Rval is not None else base_right)

    peak_val = float(y[i_peak])
    if peak_val <= base:
        return None, None

    lvl = base + float(rel) * (peak_val - base)

    # left crossing upward through lvl
    L = None
    for t in range(i_peak - 1, -1, -1):
        if y[t] <= lvl and y[min(t + 1, i_peak)] > lvl:
            L = t + 1
            break
    # right crossing downward through lvl
    R = None
    for t in range(i_peak + 1, T - 1):
        if y[t] >= lvl and y[t + 1] < lvl:
            R = t + 1
            break
    return L, R


# =========================
# Core selection (priority-driven)
# =========================
def select_keyframes_priority(
    tracks: np.ndarray,
    frame_num: int,
    agg: str,
    smooth_win: int,
    min_dist: int,
    num_peaks: int,
    num_valleys: int,
    shoulder_rel: float,
    min_prom_frac: float,
    priority: List[str],
):
    T = tracks.shape[0]
    m_raw = motion_series_from_tracks(tracks, agg=agg)
    m_sm  = moving_average_1d(m_raw, smooth_win)

    # Candidate pools (ranked by prominence)
    prom_thresh = _prom_thresh_from_frac(m_sm, min_prom_frac)
    peaks, p_prom = _find_peaks_with_prominence(m_sm, distance=max(1, min_dist), prominence=prom_thresh)
    valleys, v_prom = _find_valleys_with_prominence(m_sm, distance=max(1, min_dist), prominence=prom_thresh)

    peaks_ranked   = peaks[np.argsort(-p_prom)] if p_prom.size else np.array([], int)
    valleys_ranked = valleys[np.argsort(-v_prom)] if v_prom.size else np.array([], int)

    peak_prom_map: Dict[int, float] = {int(i): float(p) for i, p in zip(peaks.tolist(), p_prom.tolist())}
    val_prom_map:  Dict[int, float] = {int(i): float(p) for i, p in zip(valleys.tolist(), v_prom.tolist())}

    chosen: List[int] = []
    chosen_set = set()
    kept_peaks: List[int] = []
    kept_vals: List[int] = []
    kept_shoulders: List[int] = []
    shoulders_all: List[int] = []

    def _try_add(idx: int) -> bool:
        if 0 <= idx < T and idx not in chosen_set and _enforce_min_dist(chosen, idx, min_dist):
            chosen.append(idx)
            chosen_set.add(idx)
            return True
        return False

    # Priority passes
    for token in [t.strip().lower() for t in priority]:
        if len(chosen) >= frame_num:
            break

        if token == "start_end":
            for i in (0, T - 1):
                _try_add(i)

        elif token == "peaks":
            for i in peaks_ranked.tolist():
                if len(kept_peaks) >= num_peaks:
                    break
                if _try_add(int(i)):
                    kept_peaks.append(int(i))

        elif token == "valleys":
            for i in valleys_ranked.tolist():
                if len(kept_vals) >= num_valleys:
                    break
                if _try_add(int(i)):
                    kept_vals.append(int(i))

        elif token == "shoulders":
            for p in kept_peaks:
                L, R = _shoulders_for_peak(m_sm, p, rel=shoulder_rel)
                for s in (L, R):
                    if s is None:
                        continue
                    s = int(s)
                    shoulders_all.append(s)
                    if _try_add(s):
                        kept_shoulders.append(s)

        elif token == "midpoints":
            if len(chosen) < frame_num:
                chosen[:] = _gap_midpoints_fill(sorted(chosen), T, frame_num, min_dist)

    chosen.sort()

    # -------------------- PRUNE if over budget --------------------
    if len(chosen) > frame_num:
        keep = set(chosen)

        # classify
        start_end = {i for i in (0, T - 1) if i in keep}
        peak_set  = {i for i in kept_peaks if i in keep}
        val_set   = {i for i in kept_vals if i in keep}
        sh_set    = {i for i in kept_shoulders if i in keep}
        mid_set   = keep - start_end - peak_set - val_set - sh_set

        # queues (lowest importance removed first)
        q_mid = [(0.0, i) for i in sorted(mid_set)]
        q_sh  = [(float(m_sm[i]), i) for i in sorted(sh_set)]
        q_val = [(float(val_prom_map.get(i, 0.0)), i) for i in sorted(val_set)]
        q_pk  = [(float(peak_prom_map.get(i, 0.0)), i) for i in sorted(peak_set)]

        for q in (q_mid, q_sh, q_val, q_pk):
            q.sort(key=lambda t: t[0])

        def drop(queue):
            nonlocal keep
            while len(keep) > frame_num and queue:
                _, idx = queue.pop(0)
                keep.discard(idx)

        drop(q_mid)
        drop(q_sh)
        drop(q_val)
        drop(q_pk)

        # last resort: allow trimming start/end if still over
        if len(keep) > frame_num:
            for i in sorted(start_end):
                if len(keep) <= frame_num:
                    break
                keep.discard(i)

        chosen = sorted(keep)

    # -------------------- FILL if under budget --------------------
    if len(chosen) < frame_num and len(chosen) >= 2:
        chosen = _gap_midpoints_fill(chosen, T, frame_num, min_dist)

    info = dict(
        motion_raw=m_raw.tolist(),
        motion_smooth=m_sm.tolist(),
        peaks_all=peaks_ranked.tolist(),
        valleys_all=valleys_ranked.tolist(),
        peaks=kept_peaks,
        valleys=kept_vals,
        shoulders=kept_shoulders,
        selected=chosen,
        shoulders_all=list(dict.fromkeys(shoulders_all)),
        shoulders_rejected=[i for i in shoulders_all if i not in set(kept_shoulders)],
        params=dict(
            frame_num=frame_num, agg=agg, smooth_win=smooth_win, min_dist=min_dist,
            num_peaks=num_peaks, num_valleys=num_valleys,
            shoulder_rel=shoulder_rel, min_prom_frac=min_prom_frac,
            priority=priority,
        ),
    )
    return np.asarray(chosen, dtype=int), info


# =========================
# Plotting
# =========================
def plot_motion(m_raw, m_smooth, info: dict, out_png: Optional[str]):
    if not out_png:
        return
    import matplotlib.pyplot as plt

    x = np.arange(len(m_raw))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, m_raw, alpha=0.25, label="motion (raw)")
    ax.plot(x, m_smooth, label="motion (smoothed)")

    # Peaks / Valleys
    peaks_all   = np.array(info.get("peaks_all", []), dtype=int)
    valleys_all = np.array(info.get("valleys_all", []), dtype=int)
    peaks_kept  = np.array(info.get("peaks", []), dtype=int)
    valleys_kept= np.array(info.get("valleys", []), dtype=int)

    peaks_not   = np.array([i for i in peaks_all   if i not in set(peaks_kept)], dtype=int) if peaks_all.size else np.array([], int)
    valleys_not = np.array([i for i in valleys_all if i not in set(valleys_kept)], dtype=int) if valleys_all.size else np.array([], int)

    if peaks_all.size:
        ax.scatter(peaks_all, m_smooth[peaks_all], marker="^", s=60, color="#8fb1ff", label="peaks (all)")
    if peaks_not.size:
        ax.scatter(peaks_not, m_smooth[peaks_not], marker="^", s=90, facecolors="none", edgecolors="#8fb1ff", linewidths=1.5, label="peaks (not selected)")
    if peaks_kept.size:
        ax.scatter(peaks_kept, m_smooth[peaks_kept], marker="^", s=140, color="#1f77b4", label="peaks (kept)")

    if valleys_all.size:
        ax.scatter(valleys_all, m_smooth[valleys_all], marker="v", s=60, color="#ffb1a8", label="valleys (all)")
    if valleys_not.size:
        ax.scatter(valleys_not, m_smooth[valleys_not], marker="v", s=90, facecolors="none", edgecolors="#ff7f7f", linewidths=1.5, label="valleys (not selected)")
    if valleys_kept.size:
        ax.scatter(valleys_kept, m_smooth[valleys_kept], marker="v", s=140, color="#d62728", label="valleys (kept)")

    # Shoulders
    sh_all   = np.array(info.get("shoulders_all", []), dtype=int)
    sh_kept  = np.array(info.get("shoulders", []), dtype=int)
    sh_not   = np.array([i for i in sh_all if i not in set(sh_kept)], dtype=int) if sh_all.size else np.array([], int)

    if sh_all.size:
        ax.scatter(sh_all, m_smooth[sh_all], marker="x", s=100, color="#7cd992", linewidths=1.5, label="shoulders (all)")
    if sh_not.size:
        ax.scatter(sh_not, m_smooth[sh_not], marker="x", s=120, color="#8a8a8a", linewidths=2.0, label="shoulders (not selected)")
    if sh_kept.size:
        ax.scatter(sh_kept, m_smooth[sh_kept], marker="x", s=160, color="tab:green", linewidths=2.5, label="shoulders (kept)")

    # Selected (final)
    sel = np.array(info.get("selected", []), dtype=int)
    if sel.size:
        ax.scatter(sel, m_smooth[sel], facecolors="none", edgecolors="k", s=220, linewidths=2.2, label="selected")

    ax.set_xlabel("frame")
    ax.set_ylabel("overall motion")
    ax.set_title("Keyframe selection (showing selected & not selected)")

    ax.legend(
        loc="upper left", bbox_to_anchor=(1.02, 1.0),
        borderaxespad=0.0, frameon=True, framealpha=0.95,
        fontsize=9, ncol=1, handlelength=1.4, markerscale=1.0
    )

    fig.subplots_adjust(right=0.80)
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)


# =========================
# Frame saving
# =========================
def _ffprobe_frame_count(video_path: str) -> Optional[int]:
    """Return total frame count using ffprobe, or None if unavailable."""
    try:
        # First try exact count (nb_read_frames). Not all containers populate this.
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-count_frames",
            "-show_entries", "stream=nb_read_frames",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().strip()
        if out and out.isdigit():
            return int(out)

        # Fallback: duration * avg_frame_rate
        cmd = [
            "ffprobe", "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=avg_frame_rate:format=duration",
            "-of", "default=nokey=1:noprint_wrappers=1",
            video_path,
        ]
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT).decode().splitlines()
        if len(out) >= 2:
            duration = float(out[-1])
            num, den = out[0].split("/")
            rate = float(num) / float(den) if float(den) != 0 else 0.0
            approx = int(duration * rate + 0.5)
            return approx if approx > 0 else None
    except Exception:
        pass
    return None

def _read_frame_with_ffmpeg(video_path: str, index: int) -> Optional[np.ndarray]:
    """
    Extract a single frame by absolute index using ffmpeg and return as BGR np.ndarray.
    Uses select=eq(n\,index) and pipes a PNG to stdout.
    """
    # Note: In ffmpeg filter graphs, comma is a separator, so we must escape it as '\,'.
    select_expr = f"select=eq(n\\,{index})"

    cmd = [
        "ffmpeg", "-v", "error",
        "-i", video_path,
        "-vf", select_expr,
        "-vframes", "1",
        "-f", "image2pipe",
        "-vcodec", "png",
        "pipe:1",
    ]
    try:
        png_bytes = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        if not png_bytes:
            return None
        arr = np.frombuffer(png_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        return img_bgr
    except subprocess.CalledProcessError:
        return None

def save_frames(video_path: str, indices: List[int], out_dir: str,
                annotate: bool = False, labels: Optional[dict] = None):
    """
    Same API as before, but frame retrieval is done with ffmpeg instead of OpenCV.
    Requires ffmpeg/ffprobe to be installed and available on PATH.
    """
    outp = Path(out_dir)
    outp.mkdir(parents=True, exist_ok=True)

    T = _ffprobe_frame_count(video_path)
    # Keep original filtering behavior as much as possible:
    # - always enforce lower bound 0
    # - if T is known, enforce upper bound; otherwise attempt extraction and skip failures
    raw_indices = [int(j) for j in indices if j >= 0]
    idx_iter = [j for j in raw_indices if (T is None or j < T)]

    for i in idx_iter:
        bgr = _read_frame_with_ffmpeg(video_path, i)
        if bgr is None:
            # If ffprobe couldn't give T or select failed (out of range or stream issue), skip like original.
            continue

        tag = (labels or {}).get(i, "")
        name = f"{i:06d}{('-' + tag) if tag else ''}.png"

        if annotate:
            txt = tag if tag else "selected"
            org = (12, 28)
            cv2.putText(bgr, f"{i} [{txt}]", org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(bgr, f"{i} [{txt}]", org, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imwrite(str(outp / name), bgr)


# =========================
# CLI
# =========================
def parse_priority(s: str) -> List[str]:
    if not s:
        return ["start_end", "peaks", "valleys", "shoulders", "midpoints"]
    allowed = {"peaks", "valleys", "shoulders", "start_end", "midpoints"}
    return [t for t in (tok.strip().lower() for tok in s.split(",")) if t in allowed]


def main():
    ap = argparse.ArgumentParser("Keyframe selection from tracks.npy (priority-driven) + optional frame saving")
    ap.add_argument("--tracks_npy", required=True, type=str)
    ap.add_argument("--frame_num",   default=12, type=int)
    ap.add_argument("--agg",         default="median", choices=["median", "mean", "sum"])
    ap.add_argument("--smooth_win",  default=7, type=int)
    ap.add_argument("--min_dist",    default=6, type=int)
    ap.add_argument("--num_peaks",   default=2, type=int)
    ap.add_argument("--num_valleys", default=2, type=int)
    ap.add_argument("--shoulder_rel", default=0.6, type=float)
    ap.add_argument("--min_prom_frac", default=0.02, type=float,
                    help="min peak/valley prominence as a fraction of (max-min) of motion")

    ap.add_argument("--priority", default="start_end,peaks,valleys,shoulders,midpoints", type=str,
                    help="comma list: any of peaks,valleys,shoulders,start_end,midpoints")

    # plot / dump
    ap.add_argument("--plot",      default="", type=str, help="save plot PNG path")
    ap.add_argument("--dump_json", default="", type=str, help="save selection json path")

    # optional: save video frames
    ap.add_argument("--video",     default="", type=str, help="source .mp4")
    ap.add_argument("--save_dir",  default="", type=str, help="dir to save selected frames")
    ap.add_argument("--annotate",  action="store_true", help="draw index/label on saved frames")

    args = ap.parse_args()

    tracks = np.load(args.tracks_npy).astype(np.float32)
    priority = parse_priority(args.priority)

    sel_idx, info = select_keyframes_priority(
        tracks=tracks,
        frame_num=args.frame_num,
        agg=args.agg,
        smooth_win=args.smooth_win,
        min_dist=args.min_dist,
        num_peaks=args.num_peaks,
        num_valleys=args.num_valleys,
        shoulder_rel=args.shoulder_rel,
        min_prom_frac=args.min_prom_frac,
        priority=priority,
    )

    # labels for saving
    labels: Dict[int, str] = {}
    T = tracks.shape[0]
    if "start_end" in priority:
        labels[0] = "start"
        labels[T - 1] = "end"
    for i in info.get("peaks", []):     labels[int(i)] = "peak"
    for i in info.get("valleys", []):   labels[int(i)] = "valley"
    for i in info.get("shoulders", []): labels[int(i)] = "shoulder"

    # plot
    if args.plot:
        plot_motion(np.array(info["motion_raw"], np.float32),
                    np.array(info["motion_smooth"], np.float32),
                    info, args.plot)

    # save frames
    if args.video and args.save_dir:
        save_frames(args.video, sel_idx.tolist(), args.save_dir,
                    annotate=args.annotate, labels=labels)

    # json dump
    if args.dump_json:
        Path(args.dump_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.dump_json, "w") as f:
            json.dump(sel_idx.tolist(), f, indent=2)

    print("Selected frames:", " ".join(map(str, sel_idx.tolist())))


if __name__ == "__main__":
    main()
