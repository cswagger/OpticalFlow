#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Build per-object arrow scaling refs from TRAIN splits.

For each object:
  - Iterate /<OF_ROOT>/<obj>/train/*_tracks.npy
  - Derive matching video: /<VIDEO_ROOT>/<obj>/train/<id>.mp4
  - Compute max single-frame step across all points in that video
  - Normalize by video width
  - Collect across videos and take PCTL (default: 95)
Writes one JSON mapping object -> ref_frac_width.

Example:
  python build_arrow_scaling_json.py \
    --of_root /tmp2/b11902027/Phys-AD-Optical-Flow \
    --video_root /tmp2/b11902027/Phys-AD \
    --out_json /tmp2/b11902027/Phys-AD-Optical-Flow-Scaling-Info/scaling_ref_train_p95_frac_width.json \
    --pctl 95
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import cv2
import os

def stem_without_suffix(stem: str, suffix: str) -> str:
    return stem[:-len(suffix)] if stem.endswith(suffix) else stem

def video_width(video_path: Path) -> int | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    return w if w > 0 else None

def max_step_frac_width(tracks_path: Path, width_px: int) -> float | None:
    try:
        tracks = np.load(str(tracks_path)).astype(np.float32)  # (T,K,2)
    except Exception as e:
        sys.stderr.write(f"[WARN] np.load failed: {tracks_path}: {e}\n")
        return None
    if tracks.ndim != 3 or tracks.shape[-1] != 2 or tracks.shape[0] < 2:
        return None
    disp = np.diff(tracks, axis=0)           # (T-1,K,2)
    step = np.linalg.norm(disp, axis=2)      # (T-1,K)
    smax = float(step.max(initial=0.0))
    if width_px <= 0:
        return None
    return smax / float(width_px)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--of_root", required=True, type=Path,
                    help="Root of *.npy tree (e.g., Phys-AD-Optical-Flow)")
    ap.add_argument("--video_root", required=True, type=Path,
                    help="Root of videos (e.g., Phys-AD)")
    ap.add_argument("--out_json", required=True, type=Path,
                    help="Where to write the per-object JSON")
    ap.add_argument("--pctl", type=float, default=95.0,
                    help="Percentile (e.g., 95) for reference scaling")
    ap.add_argument("--chosen_obj", type=str, default="")
    args = ap.parse_args()

    of_root: Path = args.of_root
    video_root: Path = args.video_root
    out_json: Path = args.out_json
    pctl = float(args.pctl)
    chosen_obj = args.chosen_obj

    # Ensure output dir exists
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # Objects are immediate children under of_root
    objects = [d.name for d in sorted(of_root.iterdir()) if d.is_dir()]
    results = {}
    n_objects_used = 0
    
    if not chosen_obj:
        for obj in objects:
            train_dir = of_root / obj / "train"
            if not train_dir.is_dir():
                continue
            tracks_files = sorted(train_dir.glob("*.npy"))
            if not tracks_files:
                continue

            vals = []
            for npy in tracks_files:
                print(npy)
                # Example: .../<obj>/train/0000_tracks.npy -> id='0000'
                track_stem = npy.stem  # '0000_tracks'
                video_path = video_root / obj / "train" / f"{track_stem}.mp4"
                if not video_path.exists():
                    sys.stderr.write(f"[WARN] Missing video for {npy} -> {video_path}\n")
                    continue
                w = video_width(video_path)
                if w is None:
                    sys.stderr.write(f"[WARN] Cannot read width: {video_path}\n")
                    continue
                frac = max_step_frac_width(npy, w)
                if frac is None:
                    sys.stderr.write(f"[WARN] Cannot compute step for {npy}\n")
                    continue
                vals.append(frac)

            if not vals:
                sys.stderr.write(f"[WARN] No usable training samples for object '{obj}'.\n")
                continue

            ref = float(np.percentile(np.array(vals, dtype=np.float32), pctl))
            results[obj] = {
                "split": "test/norm",
                "pctl": pctl,
                "ref_frac_width": ref,
                "num_videos": len(vals),
                "note": "Reference = percentile over (max single-frame step / width) per video."
            }
            n_objects_used += 1
            print(f"[{obj}] videos={len(vals)}  p{int(pctl)}={ref:.6f} (frac of width)")

        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)

        print(f"[DONE] wrote {out_json}  (objects={n_objects_used})")
    else:
        obj = chosen_obj

        if obj not in objects:
            sys.stderr.write(f"[WARN] Chosen object '{obj}' is not in the known objects list: {objects}\n")
            sys.exit(1)

        train_dir = of_root / obj / "train"
        if not train_dir.is_dir():
            sys.stderr.write(f"[WARN] Missing train dir: {train_dir}\n")
            sys.exit(1)

        tracks_files = sorted(train_dir.glob("*.npy"))
        if not tracks_files:
            sys.stderr.write(f"[WARN] No *.npy under {train_dir}\n")
            sys.exit(1)

        vals = []
        for npy in tracks_files:
            # Example: .../<obj>/train/0000_tracks.npy -> id='0000'
            track_stem = npy.stem  # '0000_tracks'
            video_path = video_root / obj / "train" / f"{track_stem}.mp4"
            if not video_path.exists():
                sys.stderr.write(f"[WARN] Missing video for {npy} -> {video_path}\n")
                continue
            w = video_width(video_path)
            if w is None:
                sys.stderr.write(f"[WARN] Cannot read width: {video_path}\n")
                continue
            frac = max_step_frac_width(npy, w)
            if frac is None:
                sys.stderr.write(f"[WARN] Cannot compute step for {npy}\n")
                continue
            vals.append(frac)

        if not vals:
            sys.stderr.write(f"[WARN] No usable training samples for object '{obj}'.\n")
            sys.exit(1)

        ref = float(np.percentile(np.array(vals, dtype=np.float32), pctl))
        entry = {
            "split": "test/norm",
            "pctl": pctl,
            "ref_frac_width": ref,
            "num_videos": len(vals),
            "note": "Reference = percentile over (max single-frame step / width) per video."
        }

        # --- Merge into existing JSON (no overwrite of other objects) ---
        existing = {}
        try:
            with open(out_json, "r") as f:
                existing = json.load(f)
                if not isinstance(existing, dict):
                    sys.stderr.write(f"[WARN] Existing JSON root is not a dict; recreating: {out_json}\n")
                    existing = {}
        except FileNotFoundError:
            # okay: we'll create it
            existing = {}
        except json.JSONDecodeError:
            sys.stderr.write(f"[WARN] Corrupt JSON detected in {out_json}; rewriting cleanly.\n")
            existing = {}

        existing[obj] = entry

        # Atomic write to avoid corruption
        tmp_path = Path(str(out_json) + ".tmp")
        with open(tmp_path, "w") as f:
            json.dump(existing, f, indent=2)
        os.replace(tmp_path, out_json)

        print(f"[{obj}] videos={len(vals)}  p{int(pctl)}={ref:.6f} (frac of width)")
        print(f"[DONE] updated {out_json}  (objects={len(existing)})")

        

if __name__ == "__main__":
    main()
