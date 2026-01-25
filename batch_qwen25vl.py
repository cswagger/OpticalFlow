#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch runner for Qwen2.5-VL via Ollama.
- Input  images: /workspace/Phys-AD-Clean-Plot/...
- Output texts:  /workspace/Plot-Description/... (mirrors structure, .txt per image)
- Modes:
    1) Full tree scan
    2) --object <name>: generate 5 descriptions for train and for each anomaly in test
"""

from __future__ import annotations
import argparse
import os
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

# Ensure we can import the helper placed next to this script
import sys
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from qwen25vl_ollama import call_chat  # uses system+user prompts, optional images, returns str or generator


# -------------------- helpers --------------------

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

def iter_all_images(in_root: Path) -> Iterable[Path]:
    for p in sorted(in_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMG_EXTS:
            yield p

def rel_out_path(in_root: Path, out_root: Path, img_path: Path, out_ext: str = ".txt") -> Path:
    rel = img_path.relative_to(in_root)
    return (out_root / rel).with_suffix(out_ext)

def first_five_targets_for_object(in_root: Path, obj: str) -> List[Path]:
    """
    For a given object name:
      - train: first five frames under <obj>/train/
      - test:  for *each* anomaly subdir under <obj>/test/<anomaly>/, first five frames there
    If 0000..0004 exist, prefer exactly those; otherwise fall back to first five sorted by name.
    """
    targets: List[Path] = []
    obj_root = in_root / obj

    # ---- train ----
    train_dir = obj_root / "train"
    if train_dir.is_dir():
        targets.extend(pick_first_five(train_dir))

    # ---- test (per anomaly) ----
    test_root = obj_root / "test"
    if test_root.is_dir():
        for anomaly_dir in sorted([d for d in test_root.iterdir() if d.is_dir()]):
            targets.extend(pick_first_five(anomaly_dir))

    return targets

def pick_first_five(folder: Path) -> List[Path]:
    """Prefer 0000..0004 if present; else first five sorted images."""
    if not folder.exists():
        return []
    preferred = [folder / f"{i:04d}.png" for i in range(5)]
    if all(p.exists() for p in preferred):
        return preferred
    # fallback to first five images
    imgs = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS])
    return imgs[:5]

def read_prompt(src_file: Optional[str]) -> str:
    return Path(src_file).read_text(encoding="utf-8")


# -------------------- main work --------------------

def process_one(
    img_path: Path,
    in_root: Path,
    out_root: Path,
    sys_prompt: str,
    user_prompt: str,
    *,
    model: str,
    host: str,
    temperature: float,
    num_ctx: int,
    overwrite: bool,
    stream: bool,
    extra_options: Optional[dict],
) -> Tuple[Path, Optional[str]]:
    out_path = rel_out_path(in_root, out_root, img_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists() and not overwrite:
        return out_path, None  # skipped

    # Call qwen2.5vl via Ollama (one image per call)
    try:
        result = call_chat(
            system_prompt=sys_prompt,
            user_prompt=user_prompt,
            image_paths=[str(img_path)],
            model=model,
            host=host,
            stream=stream,
            temperature=temperature,
            num_ctx=num_ctx,
            extra_options=extra_options,
        )
        if stream:
            # result is a generator of chunks
            text = "".join(list(result))  # consume stream
        else:
            text = result  # type: ignore[assignment]
    except Exception as e:
        text = f"[ERROR] {type(e).__name__}: {e}"

    out_path.write_text(text, encoding="utf-8")
    return out_path, text


def main():
    ap = argparse.ArgumentParser(description="Batch describe Phys-AD plots with Qwen2.5-VL via Ollama")
    ap.add_argument("--in-root", type=Path, default=Path("/workspace/Phys-AD-Clean-Plot"),
                    help="Input image root (mirrors Phys-AD structure).")
    ap.add_argument("--out-root", type=Path, default=Path("/workspace/Plot-Description"),
                    help="Output text root (mirrors input structure).")
    ap.add_argument("--object", type=str, default="",
                    help="If provided, only run the first 5 examples for this object (train + each test anomaly).")
    # prompts
    ap.add_argument("--system-file", type=str, default="", help="Path to a file containing the system prompt.")
    ap.add_argument("--user-file", type=str, default="", help="Path to a file containing the user prompt.")
    # ollama / model options
    ap.add_argument("--model", type=str, default="qwen2.5vl:7b")
    ap.add_argument(
        "--host",
        type=str,
        default=os.environ.get("OLLAMA_HOST", "http://127.0.0.1:6666"),
    )
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--num-ctx", type=int, default=8192)
    ap.add_argument("--stream", action="store_true", help="Stream responses (assembled before writing).")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing outputs.")
    ap.add_argument("--top-p", type=float, default=None, help="Optional top_p to pass to Ollama.")
    ap.add_argument("--seed", type=int, default=None, help="Optional seed for reproducibility.")

    args = ap.parse_args()

    sys_prompt = read_prompt(args.system_file)
    user_prompt = read_prompt(args.user_file)
    if not user_prompt:
        ap.error("Please provide a user prompt via --user or --user-file.")
    # system prompt can be empty if you want

    extra_options = {}
    if args.top_p is not None:
        extra_options["top_p"] = args.top_p
    if args.seed is not None:
        extra_options["seed"] = args.seed

    in_root: Path = args.in_root.resolve()
    out_root: Path = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Build the list of images to process
    if args.object:
        imgs = first_five_targets_for_object(in_root, args.object)
        if not imgs:
            print(f"[warn] No images found for object '{args.object}' under {in_root}")
            return
        print(f"[info] Object mode: {args.object} -> {len(imgs)} images (first five in train and each test anomaly)")
    else:
        imgs = list(iter_all_images(in_root))
        if not imgs:
            print(f"[warn] No images found under {in_root}")
            return
        print(f"[info] Full-tree mode: {len(imgs)} images")

    # Run sequentially (simple & robust; you can parallelize later if needed)
    for i, img in enumerate(imgs, 1):
        outp, status = process_one(
            img, in_root, out_root, sys_prompt, user_prompt,
            model=args.model, host=args.host, temperature=args.temperature,
            num_ctx=args.num_ctx, overwrite=args.overwrite, stream=args.stream,
            extra_options=extra_options if extra_options else None,
        )
        if status is None:
            print(f"[skip] {outp}")
        else:
            print(f"[ok  ] {img.relative_to(in_root)} -> {outp.relative_to(out_root)}")

if __name__ == "__main__":
    main()
