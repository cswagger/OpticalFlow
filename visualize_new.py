#!/usr/bin/env python3
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np


# =========================
# Utilities
# =========================
def parse_bgr(s: str):
    # "b,g,r"
    parts = [int(x) for x in s.split(",")]
    if len(parts) != 3 or any(not (0 <= v <= 255) for v in parts):
        raise ValueError(f"Invalid BGR '{s}'")
    return tuple(parts)  # (b,g,r)


def load_ref_frac_width(arrow_info_json: Path, video_path: Path):
    """
    Infer object name from video path (.../<obj>/<split>/.../*.mp4)
    and fetch ref_frac_width from JSON at data[obj]['ref_frac_width'].
    """
    parts = video_path.parts
    obj = None
    for i, p in enumerate(parts):
        if p in ("train", "test") and i > 0:
            obj = parts[i - 1]
            break
    if obj is None:
        raise RuntimeError(f"Cannot infer object name from path: {video_path}")

    with open(arrow_info_json, "r") as f:
        data = json.load(f)
    if obj not in data or "ref_frac_width" not in data[obj]:
        raise KeyError(f"ref_frac_width for object '{obj}' not found in {arrow_info_json}")
    return obj, float(data[obj]["ref_frac_width"])


def load_tracks(tracks_npy: Path):
    """
    Expect shape (T, K, 2) in full-res coordinates, NaNs allowed.
    """
    arr = np.load(str(tracks_npy))
    if arr.ndim != 3 or arr.shape[2] != 2:
        raise ValueError(f"tracks npy must be (T,K,2), got {arr.shape}")
    return arr  # float, (T,K,2)


def point_avg_speed(tracks: np.ndarray):
    """
    Compute average per-frame step per point (px).
    tracks: (T,K,2)
    return: (K,) average speed
    """
    diffs = tracks[1:] - tracks[:-1]            # (T-1,K,2)
    d = np.linalg.norm(diffs, axis=2)           # (T-1,K)
    avg = np.nanmean(d, axis=0)                 # (K,)
    avg = np.nan_to_num(avg, nan=0.0, posinf=0.0, neginf=0.0)
    return avg


def select_top_k(avg_speed: np.ndarray, k: int):
    k = max(0, min(k, avg_speed.shape[0]))
    if k == 0:
        return np.zeros((0,), dtype=np.int64)
    idx = np.argpartition(-avg_speed, kth=k-1)[:k]
    idx = idx[np.argsort(-avg_speed[idx])]
    return idx.astype(np.int64)


def farthest_point_sampling_seeded(
    xy: np.ndarray,
    k: int,
    seed_pts: np.ndarray | None = None,
    seed: int = 123,
    img_size: tuple | None = None,
) -> np.ndarray:
    """
    FPS on 2D points with optional pre-seeded points (seed_pts in the SAME coord space as xy).
    Returns RELATIVE indices (into xy) of length <= k.
    """
    n = xy.shape[0]
    if n == 0 or k <= 0:
        return np.zeros((0,), np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)

    valid = np.isfinite(xy).all(axis=1)
    if not valid.any():
        return np.zeros((0,), np.int64)
    idx_map = np.nonzero(valid)[0]
    pts = xy[valid].astype(np.float32)

    # normalize (aspect-ratio neutral)
    if img_size is not None:
        W, H = img_size
        if W > 0 and H > 0:
            pts[:, 0] /= float(W)
            pts[:, 1] /= float(H)

    # initialize min-distance-to-chosen with seeds (if provided)
    if seed_pts is not None and len(seed_pts) > 0:
        seeds = np.asarray(seed_pts, dtype=np.float32)
        if img_size is not None:
            W, H = img_size
            if W > 0 and H > 0:
                seeds = seeds.copy()
                seeds[:, 0] /= float(W)
                seeds[:, 1] /= float(H)
        # min distance to any seed
        d2 = np.full(len(pts), np.inf, dtype=np.float32)
        for s in seeds:
            diff = pts - s
            d2 = np.minimum(d2, (diff * diff).sum(axis=1))
    else:
        # start from a random first point
        rng = np.random.default_rng(seed)
        first = int(rng.integers(0, len(pts)))
        d2 = np.full(len(pts), np.inf, dtype=np.float32)
        s = pts[first]
        diff = pts - s
        d2 = np.minimum(d2, (diff * diff).sum(axis=1))
        # ensure we won't pick the same index first twice
        d2[first] = -np.inf

    chosen_local = []
    for _ in range(k):
        nxt = int(np.argmax(d2))
        if not np.isfinite(d2[nxt]) or d2[nxt] <= 0:
            break
        chosen_local.append(nxt)
        # update distances w.r.t. new chosen
        s = pts[nxt]
        diff = pts - s
        d2 = np.minimum(d2, (diff * diff).sum(axis=1))
        d2[chosen_local] = -np.inf

    return idx_map[np.array(chosen_local, dtype=np.int64)]

# =========================
# Drawing (AA + optional overlay)
# =========================
def draw_trail(frame, pt_xy, trail_xy, color_bgr, thickness=2, aa=True, overlay_alpha=None):
    canvas = frame.copy() if overlay_alpha is not None else frame
    line_type = cv2.LINE_AA if aa else cv2.LINE_8

    if trail_xy is not None and len(trail_xy) > 1:
        poly = np.round(trail_xy).astype(np.int32)
        cv2.polylines(canvas, [poly], False, color_bgr, thickness, line_type)

    c = tuple(np.round(pt_xy).astype(int))
    cv2.circle(canvas, c, max(1, thickness), color_bgr, -1, line_type)

    if overlay_alpha is not None:
        cv2.addWeighted(canvas, overlay_alpha, frame, 1.0 - overlay_alpha, 0, dst=frame)

def extend_endpoint(p0, p1, scale=2.0, max_len_px=None):
    p0v = np.asarray(p0, dtype=np.float32)
    p1v = np.asarray(p1, dtype=np.float32)
    v   = p1v - p0v
    L   = float(np.linalg.norm(v))
    if L < 1e-6:
        return tuple(np.round(p1v).astype(int))  # nothing to extend
    u = v / L
    new_L = L * float(scale)
    if max_len_px is not None:
        new_L = min(new_L, float(max_len_px))
    p1_ext = p0v + u * new_L
    return tuple(np.round(p1_ext).astype(int))

def draw_arrow(frame, p_from, p_to, color_bgr, thickness=2, outline_thick=0, aa=True, overlay_alpha=None, width=1920):
    canvas = frame.copy() if overlay_alpha is not None else frame
    line_type = cv2.LINE_AA if aa else cv2.LINE_8
    p0 = tuple(np.round(p_from).astype(int))
    p1 = tuple(np.round(p_to).astype(int))

    # make the body 3× longer, but clamp to 0.08*width if you want
    p1_long = extend_endpoint(p0, p1, scale=2.0, max_len_px=0.03*width)  # or =arrow_max_px

    if outline_thick > 0:
        cv2.arrowedLine(canvas, p0, p1_long, (0,0,0),
                        thickness + 2*outline_thick, line_type, 0, 0.45)
    cv2.arrowedLine(canvas, p0, p1_long, color_bgr,
                    thickness, line_type, 0, 0.45)

    if overlay_alpha is not None:
        cv2.addWeighted(canvas, overlay_alpha, frame, 1.0 - overlay_alpha, 0, dst=frame)


# =========================
# Anti-flicker gate (hysteresis + debounce + optional EMA)
# =========================
class VisibilityGate:
    """
    Hysteresis + debounce for per-point visibility.
    - on_thresh/off_thresh in pixels
    - warmup/cooldown are consecutive frames to switch state
    - ema_alpha smooths step_len before thresholding (0 disables)
    """
    def __init__(self, on_thresh, off_thresh, warmup_frames=2, cooldown_frames=2, ema_alpha=0.0):
        self.on_thresh = float(on_thresh)
        self.off_thresh = float(off_thresh)
        self.warmup_frames = int(max(0, warmup_frames))
        self.cooldown_frames = int(max(0, cooldown_frames))
        self.ema_alpha = float(ema_alpha)
        self.visible = False
        self._on_cnt = 0
        self._off_cnt = 0
        self._ema = None

    def update(self, step_len_px):
        s = 0.0 if (step_len_px is None or not np.isfinite(step_len_px)) else float(step_len_px)

        if self.ema_alpha > 0.0:
            if self._ema is None:
                self._ema = s
            else:
                a = self.ema_alpha
                self._ema = (1 - a) * self._ema + a * s
            s_eff = self._ema
        else:
            s_eff = s

        if not self.visible:
            if s_eff >= self.on_thresh:
                self._on_cnt += 1
                if self._on_cnt >= self.warmup_frames:
                    self.visible = True
                    self._off_cnt = 0
            else:
                self._on_cnt = 0
        else:
            if s_eff < self.off_thresh:
                self._off_cnt += 1
                if self._off_cnt >= self.cooldown_frames:
                    self.visible = False
                    self._on_cnt = 0
                    if self.ema_alpha > 0.0:
                        self._ema = None
            else:
                self._off_cnt = 0

        return self.visible


# =========================
# Main
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, type=Path)
    ap.add_argument("--tracks_npy", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)

    # visuals
    ap.add_argument("--mode", default="trails_arrows", choices=["trails_arrows"])
    ap.add_argument("--trail_len", type=int, default=10)
    ap.add_argument("--color_mode", default="fixed", choices=["fixed"])
    ap.add_argument("--fixed_bgr", default="0,140,255")  # B,G,R
    ap.add_argument("--arrow_thick", type=int, default=3)
    ap.add_argument("--arrow_outline_thick", type=int, default=1)

    # scaling & thresholds
    ap.add_argument("--arrow_max_frac", type=float, default=0.08,
                    help="Max arrow length as a fraction of frame width")
    ap.add_argument("--min_vis_step_frac", type=float, default=0.0005,
                    help="Base threshold: step < this * (ref_frac_width*width) is considered low motion")
    ap.add_argument("--arrow_info_json", required=True, type=Path,
                    help="JSON with per-object ref_frac_width")

    # anti-flicker knobs
    ap.add_argument("--vis_hysteresis", type=float, default=0.25,
                    help="ON threshold = base*(1+this); OFF threshold = base")
    ap.add_argument("--vis_warmup", type=int, default=2,
                    help="Frames >= ON threshold required to show")
    ap.add_argument("--vis_cooldown", type=int, default=2,
                    help="Frames < OFF threshold required to hide")
    ap.add_argument("--vis_ema", type=float, default=0.25,
                    help="EMA alpha for step smoothing before gating (0 disables)")

    # point selection
    ap.add_argument("--choose_from_top", type=int, default=500,
                    help="First pick top-K points by average speed")
    ap.add_argument("--chosen_point_num", type=int, default=50,
                    help="Then choose this many well-separated points from the top-K set")
    ap.add_argument("--force_top_n", type=int, default=0,
                    help="If >0, bypass spatial spreading and select the first N highest-motion points")
    ap.add_argument("--seed", type=int, default=123)

    args = ap.parse_args()

    # Load ref scale
    obj_name, ref_frac_width = load_ref_frac_width(args.arrow_info_json, args.video)
    if ref_frac_width <= 0:
        print(f"[WARN] ref_frac_width for {obj_name} <= 0, got {ref_frac_width}; results may be odd.", file=sys.stderr)

    # Video info
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {args.video}")
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS)
    if not (fps > 0):
        fps = 30.0

    # Load tracks
    tracks = load_tracks(args.tracks_npy)  # (T,K,2)
    T, K, _ = tracks.shape

    # Align to video frame count (if needed)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames > 0 and total_frames < T:
        print(f"[WARN] Video has {total_frames} frames but tracks have {T}; will process {total_frames} frames.", file=sys.stderr)
        T = min(T, total_frames)

    # Point selection
    avg = point_avg_speed(tracks)                          # (K,)
    top_idx = select_top_k(avg, args.choose_from_top)      # (K_top,)
    if top_idx.size == 0:
        raise RuntimeError("No points available after top-k selection.")

    first_xy = tracks[0, top_idx, :]                       # (K_top,2)
    mask = np.isfinite(first_xy).all(axis=1)               # keep only valid at frame 0
    top_idx = top_idx[mask]
    first_xy = first_xy[mask]
    if top_idx.size == 0:
        raise RuntimeError("All top-k points are invalid at first frame.")

    # ----- HYBRID: force top-N, then spread the rest -----
    N_force = max(0, int(args.force_top_n))               # new flag you already added
    N_total = int(args.chosen_point_num)

    if N_force >= N_total:
        # just take the first N_total by motion
        chosen_idx = top_idx[:N_total].astype(np.int64)
        print(f"[INFO] Forcing top-{N_total} by motion (no spatial spreading).")
    else:
        # forced part
        forced = top_idx[:N_force].astype(np.int64)
        forced_xy = first_xy[:N_force]                    # coords of forced (for seeding)
        # remaining candidate pool
        rem_top_idx = top_idx[N_force:]
        rem_first_xy = first_xy[N_force:]
        need = max(0, N_total - N_force)

        if need == 0 or rem_top_idx.size == 0:
            chosen_idx = forced
            print(f"[INFO] Only forced top-{N_force} used (no remaining picks).")
        else:
            # spread picks from remaining, seeded by forced coords
            rem_rel = farthest_point_sampling_seeded(
                rem_first_xy, k=min(need, rem_top_idx.size),
                seed_pts=forced_xy, seed=args.seed, img_size=(width, height)
            )
            chosen_idx = np.concatenate([forced, rem_top_idx[rem_rel].astype(np.int64)])
            print(f"[INFO] Forced {len(forced)} + spread {len(chosen_idx)-len(forced)} = {len(chosen_idx)}")


    # Scaling & thresholds (pixels)
    arrow_max_px = args.arrow_max_frac * width
    denom = max(ref_frac_width * width, 1e-6)  # reference step in px
    scale_px = arrow_max_px / denom

    base_thresh_px = args.min_vis_step_frac * denom
    on_thresh = base_thresh_px * (1.0 + max(0.0, args.vis_hysteresis))
    off_thresh = base_thresh_px

    # Colors & thickness
    color_bgr = parse_bgr(args.fixed_bgr)
    thick = args.arrow_thick
    outline = max(0, int(args.arrow_outline_thick))
    trail_len = max(0, args.trail_len)

    # Writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(args.out), fourcc, fps, (width, height))
    if not out.isOpened():
        raise RuntimeError(f"Cannot open writer for: {args.out}")

    # Per-point state
    trails = [[] for _ in range(len(chosen_idx))]
    gates = [
        VisibilityGate(on_thresh, off_thresh,
                       warmup_frames=args.vis_warmup,
                       cooldown_frames=args.vis_cooldown,
                       ema_alpha=args.vis_ema)
        for _ in range(len(chosen_idx))
    ]

    # Render
    for t in range(T):
        ok, frame = cap.read()
        if not ok:
            break

        curr_pts = tracks[t, chosen_idx, :]                       # (N,2)
        valid_curr = np.isfinite(curr_pts).all(axis=1)

        if t > 0:
            prev_pts = tracks[t-1, chosen_idx, :]
            valid_prev = np.isfinite(prev_pts).all(axis=1)
        else:
            prev_pts = None
            valid_prev = np.zeros(len(chosen_idx), dtype=bool)

        for i in range(len(chosen_idx)):
            # need both frames valid to compute the current step
            if not valid_curr[i] or not valid_prev[i]:
                gates[i].update(None)  # treat as 0 for gating
                continue

            step_vec = curr_pts[i] - prev_pts[i]
            step_len = float(np.linalg.norm(step_vec))
            visible = gates[i].update(step_len)
            if not visible:
                continue

            # Update trail only when visible
            trails[i].append(curr_pts[i].copy())
            if len(trails[i]) > trail_len:
                trails[i] = trails[i][-trail_len:]

            # Draw trail (needs ≥ 2 points)
            if len(trails[i]) >= 2:
                trail_xy = np.vstack(trails[i])
                draw_trail(frame, curr_pts[i], trail_xy, color_bgr,
                           thickness=max(1, thick-1))

            # Draw arrow (scaled & clamped)
            if step_len > 1e-6:
                unit = step_vec / step_len
            else:
                unit = np.array([0.0, 0.0], dtype=np.float32)

            arrow_len = min(step_len * scale_px, arrow_max_px)
            p_from = curr_pts[i]
            p_to   = curr_pts[i] + unit * arrow_len
            draw_arrow(frame, p_from, p_to, color_bgr,
                       thickness=thick, outline_thick=outline, width=width)

        out.write(frame)

    cap.release()
    out.release()
    print(f"[DONE] Wrote overlay to {args.out}")
    print(f"Object={obj_name}  ref_frac_width={ref_frac_width:.6f}  arrow_max_px={arrow_max_px:.2f}  "
          f"base_thresh_px={base_thresh_px:.3f} on={on_thresh:.3f} off={off_thresh:.3f}")


if __name__ == "__main__":
    main()
