#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time, cv2, numpy as np, csv
from pathlib import Path
from tqdm import tqdm

# ---------------- utils ----------------

def sample_points_grid(W:int, H:int, cols:int, rows:int, margin:float=0.0) -> np.ndarray:
    """
    Regular grid over the full frame. margin is a fraction of width/height
    kept empty around the borders.
    Returns float32 array of shape (cols*rows, 2) with (x,y).
    """
    if cols <= 0 or rows <= 0:
        return np.zeros((0,2), np.float32)
    x0 = int(W * margin); x1 = int(W * (1.0 - margin))
    y0 = int(H * margin); y1 = int(H * (1.0 - margin))
    xs = np.linspace(x0, max(x1, x0+1), cols)
    ys = np.linspace(y0, max(y1, y0+1), rows)
    pts = np.array([[x, y] for y in ys for x in xs], dtype=np.float32)
    return pts

def create_tvl1_or_die():
    """Create TV-L1 optical flow (opencv-contrib)."""
    if hasattr(cv2, "optflow"):
        if hasattr(cv2.optflow, "DualTVL1OpticalFlow_create"):
            return cv2.optflow.DualTVL1OpticalFlow_create()
        if hasattr(cv2.optflow, "createOptFlow_DualTVL1"):
            return cv2.optflow.createOptFlow_DualTVL1()
    raise RuntimeError("OpenCV w/o contrib: cv2.optflow (DualTVL1) not available.")

def _read_first_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise RuntimeError(f"Cannot open video: {video_path}")
    ok, bgr0 = cap.read(); cap.release()
    if not ok or bgr0 is None: raise RuntimeError(f"Failed to read first frame: {video_path}")
    return bgr0

# ---------------- TV-L1 tracker (full-frame with optional downscale) ----------------
def tvl1_track_points_roi(video_path: str, points_xy: np.ndarray,
                          out_path="tracked_tvl1_grid.mp4",
                          max_dim=640, show_progress=True):
    bgr0 = _read_first_frame(video_path)
    H, W = bgr0.shape[:2]

    # full-frame ROI
    x0, y0, x1, y1 = 0, 0, W, H
    roiW, roiH = W, H

    # working size
    scale = min(1.0, max_dim / max(roiH, roiW))
    newW, newH = (int(roiW*scale + 0.5), int(roiH*scale + 0.5))
    if newW < 2 or newH < 2:
        scale, newW, newH = 1.0, roiW, roiH

    # scale seed points
    pts_cs = points_xy.astype(np.float32).copy()
    pts_cs[:,0] = (pts_cs[:,0] - x0) * scale
    pts_cs[:,1] = (pts_cs[:,1] - y0) * scale

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    ok, bgr = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError("Unexpected read failure on frame 0")
    crop0 = bgr[y0:y1, x0:x1]
    if scale < 1.0:
        crop0 = cv2.resize(crop0, (newW, newH), interpolation=cv2.INTER_AREA)
    prev = cv2.cvtColor(crop0, cv2.COLOR_BGR2GRAY)

    tvl1 = create_tvl1_or_die()
    tracks_cs = [pts_cs.copy()]

    # progress bar setup
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    total_pairs = max(0, total_frames - 1)

    # main loop
    with tqdm(total=total_pairs if show_progress and total_pairs > 0 else None,
              desc="TV-L1 pairs", unit="pair", disable=not show_progress,
              dynamic_ncols=True) as pbar:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            crop = bgr[y0:y1, x0:x1]
            if scale < 1.0:
                crop = cv2.resize(crop, (newW, newH), interpolation=cv2.INTER_AREA)
            nxt = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

            flow = tvl1.calc(prev, nxt, None)  # (Hc,Wc,2)

            px = np.clip(tracks_cs[-1][:,0], 0, newW-1).astype(np.float32)
            py = np.clip(tracks_cs[-1][:,1], 0, newH-1).astype(np.float32)

            # bilinear sample of flow at (px,py)
            x0f = np.floor(px).astype(np.int32); y0f = np.floor(py).astype(np.int32)
            x1f = np.clip(x0f+1, 0, newW-1);     y1f = np.clip(y0f+1, 0, newH-1)
            wx  = (px - x0f)[:,None];            wy  = (py - y0f)[:,None]
            f00 = flow[y0f, x0f]; f10 = flow[y0f, x1f]
            f01 = flow[y1f, x0f]; f11 = flow[y1f, x1f]
            fx  = (1-wx)*((1-wy)*f00 + wy*f01) + wx*((1-wy)*f10 + wy*f11)

            nxt_pts = tracks_cs[-1] + fx
            nxt_pts[:,0] = np.clip(nxt_pts[:,0], 0, newW-1)
            nxt_pts[:,1] = np.clip(nxt_pts[:,1], 0, newH-1)
            tracks_cs.append(nxt_pts)

            prev = nxt
            if show_progress and pbar is not None:
                pbar.update(1)

    # **** you lost these lines; add them back ****
    cap.release()
    tracks_full = np.stack(tracks_cs, axis=0)
    tracks_full[...,0] = tracks_full[...,0] / scale + x0
    tracks_full[...,1] = tracks_full[...,1] / scale + y0
    # *********************************************

    # optional render
    if out_path and out_path.lower() != "none":
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 24
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(out_path, fourcc, fps, (W, H))
        base_colors = [(255, 64, 64), (64, 255, 64), (64, 64, 255),
                       (255, 192, 64), (64, 255, 255), (255, 64, 255)]
        T = tracks_full.shape[0]; t = 0
        while True:
            ok, bgr = cap.read()
            if not ok or t >= T: break
            frame = bgr.copy()
            p_now = tracks_full[t]; p_prev = tracks_full[t-1] if t>0 else p_now
            for i, (p0, p1) in enumerate(zip(p_prev, p_now)):
                x0i,y0i = int(p0[0]), int(p0[1]); x1i,y1i = int(p1[0]), int(p1[1])
                col = base_colors[i % len(base_colors)]
                if t>0: cv2.line(frame, (x0i,y0i), (x1i,y1i), col, 5, cv2.LINE_AA)
                cv2.circle(frame, (x1i,y1i), 5, col, -1)
            vw.write(frame); t += 1
        vw.release(); cap.release()

    return tracks_full

# ---------------- saving helpers ----------------

def save_points_csv(path: str, pts: np.ndarray):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["id","x","y"])
        for i,(x,y) in enumerate(pts):
            w.writerow([i, float(x), float(y)])

def save_tracks_csv(path: str, tracks: np.ndarray):
    """
    tracks: (T,K,2) -> CSV rows: t, id, x, y
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    T, K = tracks.shape[:2]
    with open(path, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t","id","x","y"])
        for t in range(T):
            for i in range(K):
                x, y = tracks[t, i]
                w.writerow([t, i, float(x), float(y)])

# ---------------- CLI ----------------

def main():
    import argparse
    ap = argparse.ArgumentParser("TV-L1 tracker seeded by a 500x500 full-frame grid (no masks).")
    ap.add_argument("--video", required=True, type=str, help="Path to video")
    ap.add_argument("--out",   default="tracked_tvl1_grid.mp4", type=str, help="Output MP4 (or 'none')")
    ap.add_argument("--max_dim", type=int, default=640, help="Max dim for TV-L1 downscale")
    ap.add_argument("--no_render", action="store_true", help="Skip writing the overlay video")
    ap.add_argument("--save_tracks_npy", type=str, default="", help="Path to save tracks as .npy")
    ap.add_argument("--save_tracks_csv", type=str, default="", help="Path to save tracks as .csv")
    ap.add_argument("--save_seeds_npy",  type=str, default="", help="Path to save initial points as .npy")
    ap.add_argument("--save_seeds_csv",  type=str, default="", help="Path to save initial points as .csv")
    ap.add_argument("--grid_col", type=int, default=500, help="Set the grid's point number per column")
    ap.add_argument("--grid_row", type=int, default=500, help="Set the grid's point number per row")
    args = ap.parse_args()

    # first frame size
    bgr0 = _read_first_frame(args.video)
    H, W = bgr0.shape[:2]

    # Default 500 x 500 grid over the whole frame (no margin)
    pts = sample_points_grid(W, H, cols=args.grid_col, rows=args.grid_row, margin=0.0)
    if pts.shape[0] == 0:
        raise SystemExit("Grid produced no points (unexpected).")

    # track
    t0 = time.time()
    out_path = None if args.no_render else args.out
    tracks = tvl1_track_points_roi(args.video, pts, out_path=out_path,
                                max_dim=args.max_dim, show_progress=True)

    dt = time.time() - t0
    pairs = tracks.shape[0] - 1
    print(f"[DONE] {pairs} frame-pairs  avg {dt*1000/max(1,pairs):.1f} ms/pair  -> {out_path or 'no render'}")
    print("tracks:", tracks.shape)

    # save tracks if requested
    if args.save_tracks_npy:
        Path(args.save_tracks_npy).parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_tracks_npy, tracks.astype(np.float32))
    if args.save_tracks_csv:
        save_tracks_csv(args.save_tracks_csv, tracks)

if __name__ == "__main__":
    main()
