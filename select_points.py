# select_points.py
import numpy as np
import cv2
from pathlib import Path
from typing import Tuple

# ---------------- I/O helpers ----------------
def read_binary_mask(mask_path: str, target_wh: Tuple[int, int]) -> np.ndarray:
    """
    Load a mask image and return uint8 {0,255} aligned to (W,H).
    White/nonzero = object.
    """
    p = Path(mask_path)
    m = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(mask_path)
    if m.ndim == 3:
        # prefer alpha if available, else grayscale
        m = m[..., 3] if (m.shape[2] == 4 and np.any(m[..., 3] > 0)) else cv2.cvtColor(m, cv2.COLOR_BGR2GRAY)
    W, H = target_wh
    if m.shape[:2] != (H, W):
        m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    # binarize to {0,255}
    if m.dtype != np.uint8 or not np.array_equal(np.unique(m), np.array([0, 255], np.uint8)):
        _, m = cv2.threshold(m.astype(np.uint8), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    return m

# ---------------- geometry / metrics ----------------
def farthest_point_sampling(xy: np.ndarray, k: int, seed: int = 123) -> np.ndarray:
    """
    Farthest point sampling on 2D points.
    Returns indices (into xy) of length <= k.
    """
    n = xy.shape[0]
    if n == 0 or k <= 0:
        return np.zeros((0,), np.int64)
    if k >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(0, n))]
    d2 = np.full(n, np.inf, np.float32)
    for _ in range(1, k):
        last = xy[chosen[-1]]
        diff = xy - last
        d2 = np.minimum(d2, (diff * diff).sum(axis=1))
        chosen.append(int(np.argmax(d2)))
    return np.array(chosen, dtype=np.int64)

def path_length(tracks: np.ndarray) -> np.ndarray:
    """
    tracks: (T,K,2) -> per-point total path length (K,)
    """
    disp = np.diff(tracks, axis=0)      # (T-1,K,2)
    step = np.linalg.norm(disp, axis=2) # (T-1,K)
    return step.sum(axis=0)             # (K,)

# ---------------- NEW adaptive selection ----------------
def select_points_adaptive(
    tracks: np.ndarray,
    mask0: np.ndarray,
    *,
    # Mask group: area-based count
    base_points_per_area: int = 20,     # ~30 points for the "base area"
    base_area_wh: Tuple[int, int] = (720, 480),
    min_mask_points: int = 10,
    max_mask_points: int = 80,
    # Top-movers group
    top_pool: int = 100,                # consider top-100 by total motion
    top_pick: int = 20,                 # then FPS-pick 30 among them
    seed: int = 123
):
    """
    Implements your new rule (#3):

    - Points on the mask:
        * Compute mask area and convert to a target count using a density
          of (base_points_per_area / (base_area_wh[0]*base_area_wh[1])).
        * Clamp to [min_mask_points, max_mask_points].
        * Pick that many well-separated points from positions inside the mask
          (using FPS on frame-0 coordinates).

    - Points with highest movement:
        * Rank points by total path length (whole video).
        * Take top_pool (e.g., 100), then FPS-pick top_pick (e.g., 30) by initial positions.
        * Ensure these are disjoint from the mask group.

    Returns:
        idx_mask, idx_top, idx_all  (np.int64 arrays)
    """
    assert tracks.ndim == 3 and tracks.shape[-1] == 2, "tracks must be (T,K,2)"
    H, W = mask0.shape[:2]
    T, K, _ = tracks.shape
    p0 = tracks[0]  # (K,2)

    # --- mask group: adaptive count by area ---
    mask_area = int((mask0 > 0).sum())
    base_w, base_h = base_area_wh
    base_area = float(max(1, base_w * base_h))
    density = float(base_points_per_area) / base_area                # points per pixel
    target_mask_pts = int(round(density * float(mask_area)))         # area * density
    target_mask_pts = int(np.clip(target_mask_pts, min_mask_points, max_mask_points))

    # candidates inside mask
    xi = np.clip(p0[:, 0].round().astype(int), 0, W - 1)
    yi = np.clip(p0[:, 1].round().astype(int), 0, H - 1)
    inside = (mask0[yi, xi] > 0)
    idx_in = np.where(inside)[0]

    if idx_in.size > 0:
        k_mask = min(target_mask_pts, idx_in.size)
        idx_mask_local = farthest_point_sampling(p0[idx_in], k=k_mask, seed=seed)
        idx_mask = idx_in[idx_mask_local]
    else:
        idx_mask = np.zeros((0,), np.int64)

    # --- top-movers group ---
    motion = path_length(tracks)                  # (K,)
    poolN = min(top_pool, K)
    top_ids = np.argsort(-motion)[:poolN]         # global indices of top movers

    # exclude mask picks
    used = set(map(int, idx_mask))
    pool = np.array([i for i in top_ids if i not in used], dtype=np.int64)

    if pool.size > 0:
        k_top = min(top_pick, pool.size)
        idx_top_local = farthest_point_sampling(p0[pool], k=k_top, seed=seed + 1)
        idx_top = pool[idx_top_local]
    else:
        idx_top = np.zeros((0,), np.int64)

    # union (sorted unique)
    idx_all = np.unique(np.concatenate([idx_mask, idx_top])).astype(np.int64)
    return idx_mask, idx_top, idx_all

# ---------------- Backward-compat wrapper (optional) ----------------
def select_100(tracks: np.ndarray, mask0: np.ndarray, seed: int = 123):
    """
    Legacy signature kept for compatibility. Internally calls select_points_adaptive
    with defaults that roughly mimic "≤50 mask + ≤50 top movers".
    """
    return select_points_adaptive(
        tracks, mask0,
        base_points_per_area=50,        # roughly ~50 for a 720x480 base
        base_area_wh=(720, 480),
        min_mask_points=10,
        max_mask_points=50,
        top_pool=300,
        top_pick=50,
        seed=seed
    )
