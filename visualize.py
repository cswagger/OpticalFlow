#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
viz_tracks.py
- Loads tracks.npy (T,K,2)
- Auto-selects points by your new rule:
    * on-mask: FPS, count ~ (mask_area / (720*480)) * 30 (tunable)
    * top-movers: take top 100 by total path; FPS-pick 30
- Filters out low-motion points (absolute or relative options available)
- Arrow scaling prefers object-level P95 reference from:
    /tmp2/b11902027/OpticalFlow/scaling_ref_train_p95_frac_width.json
  mapping that reference to arrow_max_frac * image width
  (falls back to per-video max if no reference found)
- Renders points / arrows / fading trails / both
- Hides points/trails/arrows when per-frame motion is below a threshold
- NEW: fixed orange arrows/points/trails with black outline (--color_mode fixed)
"""
from __future__ import annotations
import json, cv2, numpy as np, os
from pathlib import Path
from typing import Tuple, Optional

# ---------- try to import your helpers ----------
try:
    from select_points import read_binary_mask  # type: ignore
except Exception:
    def read_binary_mask(mask_path: str, target_wh: Tuple[int,int]) -> np.ndarray:
        p = Path(mask_path)
        m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
        if m is None: raise FileNotFoundError(mask_path)
        if m.ndim == 3:
            m = m[...,3] if (m.shape[2] == 4 and np.any(m[...,3] > 0)) else cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
        W,H = target_wh
        if m.shape[:2] != (H,W):
            m = cv2.resize(m, (W,H), interpolation=cv2.INTER_NEAREST)
        if m.dtype != np.uint8 or not np.array_equal(np.unique(m), np.array([0,255], np.uint8)):
            _, m = cv2.threshold(m.astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        return m

def per_id_colors(K: int, seed: int = 123):
    rng = np.random.default_rng(seed)
    cols = rng.integers(40, 256, size=(K,3))  # BGR
    return [tuple(int(v) for v in c) for c in cols]

def speed_to_color(speed: np.ndarray, vmax: float | None = None):
    s = np.asarray(speed, dtype=np.float32)
    if vmax is None or vmax <= 0:
        vmax = float(np.percentile(s, 95) + 1e-6)
    s = np.clip(s / vmax, 0, 1)
    out = np.zeros(s.shape + (3,), np.uint8)
    lo = s <= 0.5
    hi = ~lo
    out[lo, 0] = (255 * (1 - (s[lo] * 2))).astype(np.uint8)  # B
    out[lo, 1] = (255 * (s[lo] * 2)).astype(np.uint8)        # G
    out[lo, 2] = 0
    s2 = (s[hi] - 0.5) * 2
    out[hi, 0] = 0
    out[hi, 1] = (255 * (1 - s2)).astype(np.uint8)
    out[hi, 2] = (255 * s2).astype(np.uint8)
    return [tuple(map(int, c)) for c in out.reshape(-1,3)]

def moving_average_tracks(tracks: np.ndarray, win: int = 5):
    if win <= 1 or win % 2 == 0:
        return tracks.copy()
    T, K, _ = tracks.shape
    pad = win // 2
    pad_head = np.repeat(tracks[:1], pad, axis=0)
    pad_tail = np.repeat(tracks[-1:], pad, axis=0)
    x = np.concatenate([pad_head, tracks, pad_tail], axis=0)
    kernel = np.ones((win,1,1), dtype=np.float32) / float(win)
    sm = np.zeros_like(tracks, dtype=np.float32)
    for t in range(T):
        sm[t] = (x[t:t+win] * kernel).sum(axis=0)
    return sm

def ema_tracks(tracks: np.ndarray, alpha: float = 0.25):
    T, K, _ = tracks.shape
    out = tracks.astype(np.float32).copy()
    for t in range(1, T):
        out[t] = alpha * out[t] + (1 - alpha) * out[t-1]
    return out

def compute_motion_metrics(tracks: np.ndarray):
    disp = np.diff(tracks, axis=0)             # (T-1,K,2)
    step = np.linalg.norm(disp, axis=2)        # (T-1,K)
    max_step = step.max(axis=0)                # (K,)
    path_len = step.sum(axis=0)                # (K,)
    return step, max_step, path_len

# ---------- selection fallbacks ----------
def _fallback_fps(xy: np.ndarray, k: int, seed: int = 123) -> np.ndarray:
    n = xy.shape[0]
    if n == 0 or k <= 0: return np.zeros((0,), np.int64)
    if k >= n: return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, n))]
    d2 = np.full(n, np.inf, np.float32)
    for _ in range(1, k):
        last = xy[chosen[-1]]
        diff = xy - last
        d2 = np.minimum(d2, (diff*diff).sum(axis=1))
        chosen.append(int(np.argmax(d2)))
    return np.array(chosen, dtype=np.int64)

def _fallback_select_points_adaptive(
    tracks: np.ndarray, mask0: np.ndarray,
    base_points_per_area: int = 30, base_area_wh: Tuple[int,int] = (720,480),
    min_mask_points: int = 10, max_mask_points: int = 80,
    top_pool: int = 100, top_pick: int = 30, seed: int = 123
):
    T, K, _ = tracks.shape
    H, W = mask0.shape[:2]
    p0 = tracks[0]
    # mask group
    mask_area = int((mask0 > 0).sum())
    base_w, base_h = base_area_wh
    density = float(base_points_per_area) / float(max(1, base_w*base_h))
    target_mask_pts = int(np.clip(round(density * mask_area), min_mask_points, max_mask_points))
    xi = np.clip(p0[:,0].round().astype(int), 0, W-1)
    yi = np.clip(p0[:,1].round().astype(int), 0, H-1)
    inside = (mask0[yi, xi] > 0)
    idx_in = np.where(inside)[0]
    if idx_in.size:
        k_mask = min(target_mask_pts, idx_in.size)
        loc = _fallback_fps(p0[idx_in], k_mask, seed)
        idx_mask = idx_in[loc]
    else:
        idx_mask = np.zeros((0,), np.int64)
    # top movers
    disp = np.diff(tracks, axis=0)
    step = np.linalg.norm(disp, axis=2)
    motion = step.sum(axis=0)
    poolN = min(top_pool, K)
    top_ids = np.argsort(-motion)[:poolN]
    used = set(map(int, idx_mask))
    pool = np.array([i for i in top_ids if i not in used], dtype=np.int64)
    if pool.size:
        k_top = min(top_pick, pool.size)
        loc = _fallback_fps(p0[pool], k_top, seed+1)
        idx_top = pool[loc]
    else:
        idx_top = np.zeros((0,), np.int64)
    idx_all = np.unique(np.concatenate([idx_mask, idx_top])).astype(np.int64)
    return idx_mask, idx_top, idx_all

try:
    from select_points import select_points_adaptive as _select_points_adaptive  # type: ignore
except Exception:
    _select_points_adaptive = _fallback_select_points_adaptive

# ---------- scaling reference ----------
def infer_object_name_from_path(path: str) -> Optional[str]:
    parts = Path(path).parts
    for key in ("Phys-AD-Optical-Flow", "Phys-AD"):
        if key in parts:
            i = parts.index(key)
            if i+1 < len(parts):
                return parts[i+1]
    if len(parts) >= 2:
        return parts[-2]
    return None

def load_object_p95_frac_width(json_path: str, object_name: str) -> Optional[float]:
    try:
        with open(json_path, "r") as f:
            data = json.load(f)
        if object_name in data:
            return float(data[object_name])
    except Exception:
        pass
    return None

def _parse_bgr_triplet(s: str) -> Tuple[int,int,int]:
    toks = s.replace(",", " ").split()
    if len(toks) != 3:
        raise ValueError(f"Invalid BGR triplet: {s}")
    b, g, r = [int(x) for x in toks]
    # ensure built-in ints (avoid NumPy scalars)
    b = int(max(0, min(255, b)))
    g = int(max(0, min(255, g)))
    r = int(max(0, min(255, r)))
    return (b, g, r)

# ---------- main renderer ----------
def render_tracks(
    video_path: str,
    tracks: np.ndarray,                  # (T,K,2)
    out_path: str = "viz.mp4",
    subset_indices: np.ndarray | None = None,
    mode: str = "points",                # "points" | "arrows" | "trails" | "trails_arrows"
    trail_len: int = 30,
    smooth: str = "none",                # "none" | "ma5" | "ema"
    point_radius: int = 3,
    line_thick: int = 2,                 # trail thickness (colored stroke)
    label_ids: bool = False,
    color_mode: str = "id",              # "id" | "speed" | "fixed"
    fade_tails: bool = True,             # kept for API compat (unused when hiding)
    speed_vmax: float | None = None,

    # --- arrow control ---
    arrow_thick: int = 3,                # colored stroke thickness
    arrow_outline_thick: int = 1,        # black outline thickness (0 disables)
    point_outline_thick: int = 1,        # black outline for points (0 disables)
    fixed_bgr: Tuple[int,int,int] = (0,140,255),  # used when color_mode="fixed" (orange)

    arrow_scale: float = 0.0,            # if >0, fixed pixels-per-step; if <=0 auto
    arrow_max_frac: float = 0.05,        # in auto mode, reference step maps to this*W pixels
    arrow_info_json: str = "/tmp2/b11902027/OpticalFlow/scaling_ref_train_p95_frac_width.json",
    object_name: Optional[str] = None,   # override object name if needed

    # filters
    min_step_frac: float = 0.0,
    min_path_frac: float = 0.0,
    min_step_mode: str = "abs_frac_w",   # "abs_frac_w" | "rel_global_max" | "rel_avg" | "rel_median" | "rel_p"
    min_step_rel: float = 0.5,
    min_step_refp: float = 90.0,

    # visibility (hide when too small)
    min_vis_step_frac: float = 0.002,    # step < this*W -> hidden
    min_vis_alpha: int = 30,             # kept for API compat (unused when hiding)
):
    T, K, _ = tracks.shape

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 24

    use_idx = np.arange(K, dtype=np.int32) if subset_indices is None else subset_indices.astype(np.int32)

    step_raw, max_step_raw, path_len_raw = compute_motion_metrics(tracks)

    # filtering
    if min_step_mode == "abs_frac_w":
        thr_step = float(min_step_frac) * float(W)
    else:
        if use_idx.size == 0:
            cap.release(); raise ValueError("No candidate points in subset to compute relative threshold.")
        if min_step_mode == "rel_global_max":
            ref = float(step_raw[:, use_idx].max(initial=0.0))
        else:
            ms = max_step_raw[use_idx]
            if ms.size == 0:
                cap.release(); raise ValueError("Subset empty when computing per-point max steps.")
            if min_step_mode == "rel_avg":
                ref = float(ms.mean())
            elif min_step_mode == "rel_median":
                ref = float(np.median(ms))
            elif min_step_mode == "rel_p":
                p = float(np.clip(min_step_refp, 0.0, 100.0))
                ref = float(np.percentile(ms, p))
            else:
                ref = float(ms.mean())
        thr_step = float(min_step_rel) * max(ref, 1e-9)
    thr_path = float(min_path_frac) * float(W)

    keep = np.ones(use_idx.shape[0], dtype=bool)
    if thr_step > 0:  keep &= (max_step_raw[use_idx] >= thr_step)
    if thr_path > 0:  keep &= (path_len_raw[use_idx] >= thr_path)
    filtered_idx = use_idx[keep]
    if filtered_idx.size == 0:
        cap.release()
        raise ValueError("All points filtered out. Relax thresholds.")

    # smoothing
    if smooth == "ma5":
        coords = moving_average_tracks(tracks, 5)
    elif smooth == "ema":
        coords = ema_tracks(tracks, 0.25)
    else:
        coords = tracks.astype(np.float32)

    # for coloring/visibility
    disp_sm = np.diff(coords, axis=0)             # (T-1,K,2)
    speed_all = np.linalg.norm(disp_sm, axis=2)   # (T-1,K)
    speed_frame = np.vstack([speed_all[:1], speed_all])  # (T,K)

    # arrow scale
    if arrow_scale > 0:
        scale = float(arrow_scale)
        ref_name_used = "fixed"
    else:
        obj = object_name or infer_object_name_from_path(out_path) or infer_object_name_from_path(video_path)
        p95_frac = None
        if obj:
            p95_frac = load_object_p95_frac_width(arrow_info_json, obj)
        if p95_frac and p95_frac > 0:
            scale = float(arrow_max_frac) / float(p95_frac)
            ref_name_used = f"object_p95:{obj}"
        else:
            max_step_kept = speed_all[:, filtered_idx].max(initial=0.0)
            if max_step_kept <= 1e-9:
                scale = 0.0
            else:
                scale = (float(arrow_max_frac) * float(W)) / float(max_step_kept)
            ref_name_used = "video_max"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(out_path, fourcc, fps, (W, H))

    id_cols = per_id_colors(K, seed=123)
    vis_thr = float(min_vis_step_frac) * float(W)
    fixed_col = fixed_bgr  # already BGR

    t = 0
    while True:
        ok, bgr = cap.read()
        if not ok or t >= T:
            break
        frame = bgr.copy()

        # choose colors
        if color_mode == "fixed":
            cols_all = [fixed_col] * len(filtered_idx)
        elif color_mode == "speed":
            cols_all = speed_to_color(speed_frame[t, filtered_idx], vmax= speed_vmax)
        else:
            cols_all = [id_cols[i] for i in filtered_idx]

        pts_now_all  = coords[t, filtered_idx]
        pts_prev_all = coords[t-1, filtered_idx] if t > 0 else pts_now_all
        cur_step_all = np.linalg.norm(pts_now_all - pts_prev_all, axis=1) if t > 0 \
                        else np.zeros((len(filtered_idx),), np.float32)

        # visibility mask (hide below threshold)
        keep_mask = (cur_step_all >= vis_thr) if vis_thr > 0 else np.ones_like(cur_step_all, dtype=bool)
        if not np.any(keep_mask):
            vw.write(frame); t += 1; continue

        # shrink to visible
        vis_idx   = filtered_idx[keep_mask]
        pts_now   = pts_now_all[keep_mask]
        pts_prev  = pts_prev_all[keep_mask]
        cols      = [c for k, c in enumerate(cols_all) if keep_mask[k]]

        # trails (draw visible only) -> outline first, then color
        if mode in ("trails", "trails_arrows"):
            t0 = max(0, t - trail_len)
            for j, i in enumerate(vis_idx):
                pts_ij = coords[t0:t+1, i].astype(np.int32)
                if pts_ij.shape[0] >= 2:
                    if line_thick > 0 and point_outline_thick > 0:
                        cv2.polylines(frame, [pts_ij], isClosed=False, color=(0,0,0),
                                      thickness=line_thick + 2*point_outline_thick, lineType=cv2.LINE_AA)
                    cv2.polylines(frame, [pts_ij], isClosed=False, color=cols[j],
                                  thickness=line_thick, lineType=cv2.LINE_AA)

        # arrows (visible only) -> outline first, then color
        if mode in ("arrows", "trails_arrows") and t > 0 and scale > 0:
            for j in range(len(vis_idx)):
                v = (pts_now[j] - pts_prev[j]) * scale
                x0, y0 = int(pts_prev[j,0]), int(pts_prev[j,1])
                x1, y1 = int(pts_prev[j,0] + v[0]), int(pts_prev[j,1] + v[1])
                if arrow_outline_thick > 0:
                    cv2.arrowedLine(frame, (x0,y0), (x1,y1), (0,0,0),
                                    arrow_thick + 2*arrow_outline_thick, tipLength=0.8)
                cv2.arrowedLine(frame, (x0,y0), (x1,y1), cols[j], arrow_thick, tipLength=0.8)

        # points (visible only) -> outline first, then color
        if mode in ("points", "trails", "trails_arrows"):
            for j in range(len(vis_idx)):
                x, y = int(pts_now[j,0]), int(pts_now[j,1])
                if point_outline_thick > 0:
                    cv2.circle(frame, (x,y), point_radius + point_outline_thick, (0,0,0), -1)
                cv2.circle(frame, (x,y), point_radius, cols[j], -1)
                if label_ids:
                    cv2.putText(frame, str(int(vis_idx[j])), (x+5,y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,0), 2, cv2.LINE_AA)
                    cv2.putText(frame, str(int(vis_idx[j])), (x+5,y-5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, cols[j], 1, cv2.LINE_AA)

        vw.write(frame)
        t += 1

    vw.release(); cap.release()
    print(f"[DONE] {out_path}  | kept {filtered_idx.size}/{use_idx.size} pts  | scale_ref={ref_name_used}")

# ---------- CLI ----------
def main():
    import argparse
    ap = argparse.ArgumentParser("Tracks visualizer (object-P95 arrow scaling + adaptive selection + fixed-color w/ outline)")

    # I/O
    ap.add_argument("--video", required=True, type=str)
    ap.add_argument("--tracks_npy", required=True, type=str)
    ap.add_argument("--out", default="viz.mp4", type=str)

    # selection
    ap.add_argument("--auto_select", action="store_true", help="Use adaptive mask+top-movers selection")
    ap.add_argument("--mask", type=str, default="", help="Mask image (required for auto_select)")
    ap.add_argument("--mask_base_points", type=int, default=30, help="~points per 720x480 area for mask group")
    ap.add_argument("--mask_base_w", type=int, default=720)
    ap.add_argument("--mask_base_h", type=int, default=480)
    ap.add_argument("--mask_min_points", type=int, default=10)
    ap.add_argument("--mask_max_points", type=int, default=80)
    ap.add_argument("--top_pool", type=int, default=100)
    ap.add_argument("--top_pick", type=int, default=30)

    # drawing style
    ap.add_argument("--mode", type=str, default="trails_arrows",
                    choices=["points","arrows","trails","trails_arrows"])
    ap.add_argument("--trail_len", type=int, default=30)
    ap.add_argument("--smooth", type=str, default="none", choices=["none","ma5","ema"])
    ap.add_argument("--point_radius", type=int, default=3)
    ap.add_argument("--line_thick", type=int, default=2, help="trail thickness")
    ap.add_argument("--arrow_thick", type=int, default=3, help="arrow colored stroke thickness")
    ap.add_argument("--arrow_outline_thick", type=int, default=1, help="black outline thickness for arrows (0=off)")
    ap.add_argument("--point_outline_thick", type=int, default=1, help="black outline thickness for points (0=off)")
    ap.add_argument("--label_ids", action="store_true")

    # colors & arrows
    ap.add_argument("--color_mode", type=str, default="fixed", choices=["id","speed","fixed"])
    ap.add_argument("--fixed_bgr", type=str, default="0,140,255", help="B,G,R for fixed color (only when color_mode=fixed)")
    ap.add_argument("--speed_vmax", type=float, default=0.0, help="0=auto percentile cap")

    ap.add_argument("--arrow_scale", type=float, default=0.0, help=">0 to force fixed pixels-per-step; <=0 to auto")
    ap.add_argument("--arrow_max_frac", type=float, default=0.05,
                    help="in auto mode, the reference step renders as this * image width")
    ap.add_argument("--arrow_info_json", type=str,
                    default="/tmp2/b11902027/OpticalFlow/scaling_ref_train_p95_frac_width.json",
                    help="object->p95_frac_width JSON")
    ap.add_argument("--object_name", type=str, default="", help="force object name (optional)")

    # motion filters (optional)
    ap.add_argument("--min_step_mode", type=str, default="abs_frac_w",
                    choices=["abs_frac_w", "rel_global_max", "rel_avg", "rel_median", "rel_p"])
    ap.add_argument("--min_step_frac", type=float, default=0.0)
    ap.add_argument("--min_step_rel", type=float, default=0.5)
    ap.add_argument("--min_step_refp", type=float, default=90.0)
    ap.add_argument("--min_path_frac", type=float, default=0.0)

    # visibility
    ap.add_argument("--min_vis_step_frac", type=float, default=0.0,
                help="Hide points/arrows/trails if step < this * W (0 disables).")
    ap.add_argument("--min_vis_alpha", type=int, default=30, help="kept for compat, not used when hiding")

    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    # load tracks
    tracks = np.load(args.tracks_npy).astype(np.float32)

    # choose subset
    subset = None
    if args.auto_select:
        if not args.mask:
            raise SystemExit("--auto_select requires --mask")
        cap = cv2.VideoCapture(args.video); ok, bgr0 = cap.read(); cap.release()
        if not ok or bgr0 is None:
            raise SystemExit(f"Cannot read first frame: {args.video}")
        H, W = bgr0.shape[:2]
        mask0 = read_binary_mask(args.mask, (W, H))
        try:
            from select_points import select_points_adaptive as _select_points_adaptive  # type: ignore
        except Exception:
            pass
        _, _, idx_all = _fallback_select_points_adaptive(
            tracks, mask0,
            base_points_per_area=args.mask_base_points,
            base_area_wh=(args.mask_base_w, args.mask_base_h),
            min_mask_points=args.mask_min_points,
            max_mask_points=args.mask_max_points,
            top_pool=args.top_pool,
            top_pick=args.top_pick,
            seed=args.seed
        )
        subset = idx_all.astype(np.int32)

    vmax = None if args.speed_vmax <= 0 else float(args.speed_vmax)
    fixed_bgr = tuple(int(v) for v in _parse_bgr_triplet(args.fixed_bgr))

    render_tracks(
        video_path=args.video,
        tracks=tracks,
        out_path=args.out,
        subset_indices=subset,
        mode=args.mode,
        trail_len=args.trail_len,
        smooth=args.smooth,
        point_radius=args.point_radius,
        line_thick=args.line_thick,
        label_ids=args.label_ids,
        color_mode=args.color_mode,
        speed_vmax=vmax,
        arrow_thick=args.arrow_thick,
        arrow_outline_thick=args.arrow_outline_thick,
        point_outline_thick=args.point_outline_thick,
        fixed_bgr=fixed_bgr,
        arrow_scale=args.arrow_scale,
        arrow_max_frac=args.arrow_max_frac,
        arrow_info_json=args.arrow_info_json,
        object_name=args.object_name or None,
        min_step_frac=args.min_step_frac,
        min_path_frac=args.min_path_frac,
        min_step_mode=args.min_step_mode,
        min_step_rel=args.min_step_rel,
        min_step_refp=args.min_step_refp,
        min_vis_step_frac=args.min_vis_step_frac,
        min_vis_alpha=args.min_vis_alpha,
    )

if __name__ == "__main__":
    main()
