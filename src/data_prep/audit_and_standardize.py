"""
Phase 1: Audit all raw files in data/Paragraph and data/math, standardize them into
EXIF-oriented RGB .jpg files in processed_data/clean_pages/, and create a deterministic
writer-disjoint train/val/test split (70/15/15) in processed_data/manifest.csv.
"""

import csv
import hashlib
import random
import re
from collections import Counter
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = True

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
    HEIF_AVAILABLE = True
except ImportError:
    HEIF_AVAILABLE = False


def detect_magic(path: Path) -> str:
    """Inspect first 16 bytes to identify true image container format."""
    header = path.read_bytes()[:16]
    if header.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if len(header) >= 12 and header[4:8] == b"ftyp":
        brand = header[8:12].decode("ascii", errors="ignore")
        return f"heif({brand})"
    return f"unknown({header[:8].hex()})"


def extract_writer_name(filename: str) -> str:
    """
    Google Forms / Drive submissions follow '<original_stem> - <Student Name>.<ext>'.
    Extract and normalize the student name for writer-disjoint splitting.
    """
    stem = Path(filename).stem
    if " - " in stem:
        writer = stem.rsplit(" - ", 1)[-1].strip()
    else:
        writer = stem.strip()
    writer = re.sub(r"\s+", " ", writer).strip().lower()
    return writer


def assign_writer_splits(
    writers: list[str], train_ratio: float = 0.70, val_ratio: float = 0.15, seed: int = 42
) -> dict[str, str]:
    """Deterministically assign each unique writer to train, val, or test."""
    unique_writers = sorted(set(writers))
    rng = random.Random(seed)
    rng.shuffle(unique_writers)

    n = len(unique_writers)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    split_map = {}
    for i, w in enumerate(unique_writers):
        if i < n_train:
            split_map[w] = "train"
        elif i < n_train + n_val:
            split_map[w] = "val"
        else:
            split_map[w] = "test"
    return split_map


def convert_to_clean_jpg(src: Path, dst: Path) -> Tuple[bool, Optional[int], Optional[int], str]:
    """Load image (respecting EXIF orientation), convert to RGB, and save as high-quality JPG."""
    try:
        with Image.open(src) as img:
            img = ImageOps.exif_transpose(img)
            img = img.convert("RGB")
            w, h = img.size
            dst.parent.mkdir(parents=True, exist_ok=True)
            img.save(dst, format="JPEG", quality=95)
        return True, w, h, "ok"
    except Exception as exc:
        return False, None, None, str(exc)


def run_audit_and_standardize(
    raw_root: Path = Path("data"),
    out_root: Path = Path("processed_data"),
) -> None:
    categories = [("paragraph", raw_root / "Paragraph"), ("math", raw_root / "math")]
    records = []

    for cat, folder in categories:
        if not folder.exists():
            print(f"[WARN] Folder not found: {folder}")
            continue
        for src in sorted(folder.iterdir()):
            if not src.is_file():
                continue
            writer = extract_writer_name(src.name)
            magic = detect_magic(src)
            short_hash = hashlib.md5(f"{cat}/{src.name}".encode("utf-8")).hexdigest()[:8]
            safe_writer = re.sub(r"[^a-z0-9]+", "_", writer).strip("_") or "writer"
            dst_rel = Path("clean_pages") / cat / f"{safe_writer}_{short_hash}.jpg"
            dst = out_root / dst_rel

            ok, w, h, status = convert_to_clean_jpg(src, dst)
            records.append(
                {
                    "category": cat,
                    "raw_path": str(src),
                    "clean_path": str(dst) if ok else "",
                    "writer": writer,
                    "raw_ext": src.suffix.lower(),
                    "magic": magic,
                    "width": w or 0,
                    "height": h or 0,
                    "status": status,
                }
            )

    split_map = assign_writer_splits([r["writer"] for r in records])
    for r in records:
        r["split"] = split_map[r["writer"]]

    out_root.mkdir(parents=True, exist_ok=True)
    manifest_path = out_root / "manifest.csv"
    fieldnames = [
        "category", "split", "writer", "raw_path", "clean_path",
        "raw_ext", "magic", "width", "height", "status",
    ]
    with manifest_path.open("w", newline="", encoding="utf-8") as f:
        writer_csv = csv.DictWriter(f, fieldnames=fieldnames)
        writer_csv.writeheader()
        writer_csv.writerows(records)

    ok_count = sum(1 for r in records if r["status"] == "ok")
    fail_records = [r for r in records if r["status"] != "ok"]
    print(f"Total raw files: {len(records)} | Converted OK: {ok_count} | Failed: {len(fail_records)}")
    print(f"HEIF support available: {HEIF_AVAILABLE}")
    print("Unique writers:", len(split_map))
    print("Split counts (pages):", dict(Counter(r["split"] for r in records)))
    print("Category x Split:", dict(Counter((r["category"], r["split"]) for r in records)))
    print("Detected file formats:", dict(Counter(r["magic"] for r in records)))
    if fail_records:
        print("\nFailed files:")
        for r in fail_records:
            print(f"  - {r['raw_path']} (magic={r['magic']}): {r['status']}")
    print(f"\nManifest written to: {manifest_path}")


if __name__ == "__main__":
    run_audit_and_standardize()
