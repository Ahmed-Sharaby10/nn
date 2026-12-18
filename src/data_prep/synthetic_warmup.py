"""
Optional Pretraining / Smoke-Test Helper:
Generates synthetic single-line images from the exact P01-P20 paragraphs and M01-M20
math equations using local Windows/Linux TrueType fonts + handwriting augmentations.

Two uses:
  1. Immediately verify the full PyTorch CRNN + CTC training & evaluation pipeline end-to-end.
  2. Warm-up pretraining before fine-tuning on real student handwriting lines (reduces CER!).
"""

import argparse
import csv
import random
import textwrap
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.data_prep.ground_truth import MATH_SAMPLES, PARAGRAPHS
from src.dataset import augment_handwriting_line


def find_system_fonts() -> List[Path]:
    candidates = [
        Path("C:/Windows/Fonts/segoesc.ttf"),     # Segoe Script (handwriting-like)
        Path("C:/Windows/Fonts/segoepr.ttf"),     # Segoe Print (handwriting-like)
        Path("C:/Windows/Fonts/comic.ttf"),       # Comic Sans
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/times.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf"),
    ]
    found = [p for p in candidates if p.exists()]
    return found


def build_text_lines() -> List[Tuple[str, str]]:
    """Return list of (category, single_line_text) from P01-P20 and M01-M20."""
    lines: List[Tuple[str, str]] = []
    for pid, para in PARAGRAPHS.items():
        for wrap_w in (42, 52, 62):
            for chunk in textwrap.wrap(para, width=wrap_w):
                lines.append(("paragraph", chunk.strip()))
    for mid, item in MATH_SAMPLES.items():
        for eq in item["lines"]:
            lines.append(("math", eq.strip()))
    return lines


def render_text_line(text: str, font_path: Path | None, font_size: int) -> np.ndarray:
    font = ImageFont.truetype(str(font_path), font_size) if font_path else ImageFont.load_default()
    dummy = Image.new("L", (10, 10), color=255)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 14, 10
    img = Image.new("L", (tw + 2 * pad_x, th + 2 * pad_y), color=random.randint(235, 255))
    draw = ImageDraw.Draw(img)
    ink_val = random.randint(10, 75)
    draw.text((pad_x - bbox[0], pad_y - bbox[1]), text, fill=ink_val, font=font)
    return np.array(img, dtype=np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic warmup dataset.")
    parser.add_argument("--out-dir", type=Path, default=Path("processed_data/synthetic"))
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    fonts = find_system_fonts()
    print(f"Found {len(fonts)} system fonts: {[f.name for f in fonts]}")

    pool = build_text_lines()
    img_dir = args.out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(args.samples):
        cat, text = rng.choice(pool)
        font_path = rng.choice(fonts) if fonts else None
        font_size = rng.randint(26, 40)
        arr = render_text_line(text, font_path, font_size)
        arr = augment_handwriting_line(arr, p=0.9)

        split = "train" if i < int(args.samples * 0.85) else "val"
        out_path = img_dir / f"syn_{i:05d}.png"
        cv2.imwrite(str(out_path), arr)
        rows.append(
            {
                "line_id": f"syn_{i:05d}",
                "category": cat,
                "split": split,
                "writer": "synthetic",
                "line_path": str(out_path),
                "text": text,
            }
        )

    csv_path = args.out_dir / "synthetic_lines.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["line_id", "category", "split", "writer", "line_path", "text"])
        w.writeheader()
        w.writerows(rows)

    print(f"Generated {len(rows)} synthetic lines -> {csv_path}")


if __name__ == "__main__":
    main()
