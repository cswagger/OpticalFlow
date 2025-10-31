#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Walk chosen_frames.json files and extract key frames from the matching videos
(using ffmpeg select=eq(n\,INDEX)).

Parallelism: --workers N  (default=min(8, CPU cores))
"""

from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
from typing import List, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed

def find_all_json(info_root: Path) -> List[Path]:
    """Find all chosen_frames.json under info_root."""
    return [p for p in info_root.rglob("chosen_frames.json") if p.is_file()]

def deduce_paths(info_root: Path, video_root: Path, out_root: Path, jpath: Path) -> Tuple[Path, Path]:
    """
    From an info json path, return (video_path, out_dir) based on the described layout.
      train: <obj>/train/<video_id>/chosen_frames.json -> <video_root>/<obj>/train/<video_id>.mp4
      test : <obj>/test/<anomaly>/<video_id>/chosen_frames.json -> <video_root>/<obj>/test/<anomaly>/<video_id>.mp4
    """
    rel = jpath.relative_to(info_root)
    parts = rel.parts
    if len(parts) < 3:
        raise ValueError(f"Unexpected info path depth: {jpath}")

    obj = parts[0]
    tier = parts[1]
    if tier == "train":
        if len(parts) < 4:
            raise ValueError(f"Unexpected TRAIN info path: {jpath}")
        video_id = parts[2]
        video_path = video_root / obj / "train" / f"{video_id}.mp4"
        out_dir    = out_root  / obj / "train" / video_id
    elif tier == "test":
        if len(parts) < 5:
            raise ValueError(f"Unexpected TEST info path: {jpath}")
        anomaly  = parts[2]
        video_id = parts[3]
        video_path = video_root / obj / "test" / anomaly / f"{video_id}.mp4"
        out_dir    = out_root  / obj / "test" / anomaly / video_id
    else:
        raise ValueError(f"Unknown tier '{tier}' in {jpath}")

    return video_path, out_dir

def run_ffmpeg_extract(video_path: Path, frame_idx: int, out_png: Path, overwrite: bool=False) -> bool:
    """
    Extract one frame using ffmpeg select=eq(n\,frame_idx) into out_png.
    Returns True on success, False if ffmpeg fails (e.g., out-of-range).
    """
    if out_png.exists() and not overwrite:
        return True

    select_expr = f"select=eq(n\\,{frame_idx})"
    cmd = [
        "ffmpeg", "-v", "error",
        "-i", str(video_path),
        "-vf", select_expr,
        "-vframes", "1",
        "-f", "image2",
        "-vcodec", "png",
        str(out_png)
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        return out_png.exists()
    except subprocess.CalledProcessError:
        return False

def load_frame_list(jpath: Path) -> List[int]:
    """Load the JSON list of integers."""
    with open(jpath, "r") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{jpath} does not contain a list.")
    frames = []
    for x in data:
        try:
            frames.append(int(x))
        except Exception:
            pass
    if not frames:
        raise ValueError(f"{jpath} contains no valid frame indices.")
    return frames

def process_one(info_root: Path, video_root: Path, out_root: Path, jpath: Path,
                overwrite: bool=False, dry_run: bool=False) -> Tuple[int,int,int,str]:
    """
    Process a single JSON: returns (ok_count, fail_count, total_count, progress_line).
    """
    frames = load_frame_list(jpath)
    video_path, out_dir = deduce_paths(info_root, video_root, out_root, jpath)

    if not video_path.exists():
        line = f"[MISS] video not found for {jpath} -> {video_path}"
        return (0, len(frames), len(frames), line)

    out_dir.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    for idx in frames:
        out_png = out_dir / f"{idx:04d}.png"
        if dry_run:
            ok += 1
            continue
        if run_ffmpeg_extract(video_path, idx, out_png, overwrite=overwrite):
            ok += 1
        else:
            fail += 1

    rel = jpath.relative_to(info_root)
    line = f"[DONE] {rel}  ->  {ok}/{len(frames)} extracted ({fail} fail)"
    return (ok, fail, len(frames), line)

def main():
    ap = argparse.ArgumentParser(description="Extract key frames from videos using chosen_frames.json lists (ffmpeg).")
    ap.add_argument("--info_root",  default="/tmp2/b11902027/KeyFrame-Info-No-Mask", help="Root containing chosen_frames.json files")
    ap.add_argument("--video_root", default="/tmp2/b11902027/phys-ad",              help="Root containing source videos")
    ap.add_argument("--out_root",   default="/tmp2/b11902027/KeyFrames-No-Mask",    help="Root to write PNG frames")
    ap.add_argument("--overwrite",  action="store_true", help="Overwrite existing PNGs")
    ap.add_argument("--dry_run",    action="store_true", help="Only print what would be done")
    ap.add_argument("--workers",    type=int, default=max(1, min(8, (os.cpu_count() or 4))),
                    help="Number of parallel workers (JSON files processed concurrently). Default=min(8, CPU cores)")
    args = ap.parse_args()

    info_root  = Path(args.info_root)
    video_root = Path(args.video_root)
    out_root   = Path(args.out_root)

    if not info_root.exists():
        raise SystemExit(f"info_root not found: {info_root}")
    if not video_root.exists():
        raise SystemExit(f"video_root not found: {video_root}")

    jsons = find_all_json(info_root)
    if not jsons:
        print(f"No chosen_frames.json found under {info_root}")
        return

    # Serial fallback if workers == 1
    if args.workers <= 1 or args.dry_run:
        grand_ok = grand_fail = grand_total = 0
        for j in sorted(jsons):
            ok, fail, tot, line = process_one(info_root, video_root, out_root, j,
                                              overwrite=args.overwrite, dry_run=args.dry_run)
            print(line)
            grand_ok += ok; grand_fail += fail; grand_total += tot
        print(f"\nSUMMARY: extracted {grand_ok}/{grand_total} frames  (failed {grand_fail})")
        print(f"Output root: {out_root}")
        return

    # Parallel (one JSON per worker)
    grand_ok = grand_fail = grand_total = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        fut2j = {
            ex.submit(process_one, info_root, video_root, out_root, j,
                      args.overwrite, args.dry_run): j
            for j in sorted(jsons)
        }
        for fut in as_completed(fut2j):
            try:
                ok, fail, tot, line = fut.result()
            except Exception as e:
                line = f"[ERR ] {fut2j[fut].relative_to(info_root)}  ->  {e}"
                ok = 0; fail = 0; tot = 0
            print(line)
            grand_ok += ok; grand_fail += fail; grand_total += tot

    print(f"\nSUMMARY: extracted {grand_ok}/{grand_total} frames  (failed {grand_fail})")
    print(f"Output root: {out_root}")

if __name__ == "__main__":
    main()
