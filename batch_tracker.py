#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, sys, argparse, pathlib
from pathlib import Path
import numpy as np
import cv2

# import from your existing tracker.py (the script you posted)
from tracker import (
    read_binary_mask,
    sample_points_kmeans,
    sample_points_dense_fps,
    sample_points_features_or_edges,
    sample_points_grid,
    tvl1_track_points_roi,
)

def derive_mask_path(video_path: Path, video_root: Path, mask_root: Path) -> Path:
    """
    Mirror the path under mask_root, replace suffix with .png.
    If not found, try replacing the **immediate parent folder** with 'norm'
    (useful for test/<defect>/ -> test/norm/).
    """
    rel = video_path.relative_to(video_root)
    mask_path = mask_root / rel
    mask_path = mask_path.with_suffix(".png")
    if mask_path.exists():
        return mask_path

    # try replacing the immediate parent with 'norm' (e.g., test/broken/0000.mp4 -> test/norm/0000.png)
    parts = list(rel.parts)
    if len(parts) >= 2:
        alt_parts = parts[:-2] + ["norm"] + parts[-1:]
        alt = mask_root.joinpath(*alt_parts).with_suffix(".png")
        if alt.exists():
            return alt

    return mask_path  # return the default even if missing; caller will handle existence

def main():
    ap = argparse.ArgumentParser("Batch TV-L1 from roots: videos -> masks -> tracks.npy")
    ap.add_argument("--video_root", required=True, type=str,
                    help="Root directory containing videos (e.g., /tmp2/.../Phys-AD/caster_wheel)")
    ap.add_argument("--out_root",   required=True, type=str,
                    help="Root directory where tracks .npy (and optional MP4) will be saved (e.g., /tmp2/.../Phys-AD-Optical-Flow/caster_wheel)")

    # seeding config (same semantics as tracker.py)
    ap.add_argument("--kmeans_points", type=int, default=500)
    ap.add_argument("--extra_points",  type=int, default=100)
    ap.add_argument("--extra_mode",    type=str, default="dense", choices=["dense","gftt","edges"])
    ap.add_argument("--grid_cols",     type=int, default=0)
    ap.add_argument("--grid_rows",     type=int, default=0)
    ap.add_argument("--grid_margin",   type=float, default=0.05)
    ap.add_argument("--grid_within_mask", action="store_true")

    # speed / output
    ap.add_argument("--max_dim", type=int, default=640)
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--render", action="store_true",
                    help="Also write an overlay MP4 next to the .npy")
    args = ap.parse_args()

    video_root = Path(args.video_root).resolve()
    out_root   = Path(args.out_root).resolve()

    if not video_root.exists():
        sys.exit(f"[ERR] video_root not found: {video_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    # find all mp4s under video_root
    videos = sorted(video_root.rglob("*.mp4"))
    if not videos:
        sys.exit(f"[ERR] No videos found under {video_root}")

    print(f"[INFO] Found {len(videos)} videos. Writing tracks to {out_root}")
    num_ok, num_fail = 0, 0

    for v in videos:
        try:
            rel = v.relative_to(video_root)

            # open first frame to get size
            cap = cv2.VideoCapture(str(v))
            ok, bgr0 = cap.read()
            cap.release()
            if not ok or bgr0 is None:
                print(f"[SKIP] Cannot read first frame: {v}")
                num_fail += 1
                continue
            H, W = bgr0.shape[:2]

            # read mask (aligned to HxW)
            if not mask_path.exists():
                print(f"[SKIP] Mask missing: {mask_path} (for video {v})")
                num_fail += 1
                continue
            mask0 = read_binary_mask(str(mask_path), (W, H))

            # seeds: K-Means
            pts_km = sample_points_kmeans(mask0, k=args.kmeans_points,
                                          erode_radius=1, pool_cap=20000, seed=args.seed)

            # optional extras
            if args.extra_points > 0:
                if args.extra_mode == "dense":
                    pts_ex = sample_points_dense_fps(mask0, k=args.extra_points, stride=2, seed=args.seed)
                elif args.extra_mode == "gftt":
                    pts_ex = sample_points_features_or_edges(bgr0, mask0, k=args.extra_points, seed=args.seed)
                else:
                    pts_ex = sample_points_features_or_edges(bgr0, mask0, k=args.extra_points,
                                                             gftt_quality=1.0, seed=args.seed)
            else:
                pts_ex = np.zeros((0,2), np.float32)

            # optional grid
            if args.grid_cols > 0 and args.grid_rows > 0:
                grid_mask = mask0 if args.grid_within_mask else None
                pts_grid = sample_points_grid(W, H, args.grid_cols, args.grid_rows,
                                              margin=args.grid_margin, mask_u8=grid_mask)
            else:
                pts_grid = np.zeros((0,2), np.float32)

            # union + dedupe
            pts = np.vstack([pts_km, pts_ex, pts_grid]).astype(np.float32)
            if pts.shape[0] == 0:
                print(f"[SKIP] No seeds from mask: {mask_path}")
                num_fail += 1
                continue
            ints = pts.astype(np.int32); _, idx = np.unique(ints, axis=0, return_index=True)
            pts = pts[np.sort(idx)]

            # run tracker
            out_tracks_path = (out_root / rel).with_suffix(".npy")
            out_tracks_path.parent.mkdir(parents=True, exist_ok=True)

            out_mp4_path = None
            if args.render:
                out_mp4_path = (out_root / rel).with_suffix(".mp4")

            tracks = tvl1_track_points_roi(
                video_path=str(v),
                points_xy=pts,
                out_path=(str(out_mp4_path) if out_mp4_path else "none"),
                max_dim=args.max_dim,
                show_progress=False,
            )

            np.save(str(out_tracks_path), tracks.astype(np.float32))
            print(f"[OK] {rel}  ->  {out_tracks_path.name}  (T={tracks.shape[0]}, K={tracks.shape[1]})")
            num_ok += 1

        except Exception as e:
            print(f"[FAIL] {v}: {e}")
            num_fail += 1

    print(f"[DONE] success={num_ok}  failed={num_fail}")

if __name__ == "__main__":
    main()
