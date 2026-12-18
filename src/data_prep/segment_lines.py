"""
Phase 2: Classic OpenCV Page Preprocessing & Line Segmentation Pipeline.

Steps per page:
  1. Illumination normalization (shadow removal via large-kernel background division).
  2. Mild deskew (-5 deg to +5 deg via horizontal projection variance maximization).
  3. Notebook ruled-line suppression (morphological wide-horizontal line removal).
  4. Horizontal projection profile + connected-component line extraction.
  5. Save cropped line images + debug visualization overlays + lines_to_label.csv.
"""

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np


def normalize_illumination(gray: np.ndarray) -> np.ndarray:
    """Remove uneven lighting and shadows by dividing by estimated paper background."""
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=35, sigmaY=35)
    norm = cv2.divide(gray, np.maximum(bg, 1), scale=255)
    return norm


def build_ink_mask(norm_gray: np.ndarray, suppress_ruled_lines: bool = True) -> np.ndarray:
    """Create a binary ink mask (255 = ink, 0 = background) and suppress ruled lines."""
    blur = cv2.GaussianBlur(norm_gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        blur,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=12,
    )

    # Remove tiny salt noise
    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_small)

    if suppress_ruled_lines:
        h, w = binary.shape
        # Detect long continuous horizontal lines (notebook rules / borders)
        line_w = max(40, w // 6)
        horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (line_w, 1))
        detected_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horiz_kernel)
        # Subtract detected rules, then restore vertical ink strokes that crossed them
        no_rules = cv2.subtract(binary, detected_lines)
        vert_restore = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
        no_rules = cv2.morphologyEx(no_rules, cv2.MORPH_CLOSE, vert_restore)
        return no_rules

    return binary


def estimate_skew_angle(ink_mask: np.ndarray, max_angle: float = 4.0, step: float = 0.5) -> float:
    """Estimate small page skew angle by maximizing variance of horizontal projection."""
    h, w = ink_mask.shape
    # Downscale for fast skew search
    scale = min(1.0, 800.0 / max(h, w))
    small = cv2.resize(ink_mask, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape
    center = (sw / 2.0, sh / 2.0)

    best_angle = 0.0
    best_score = -1.0
    angles = np.arange(-max_angle, max_angle + 1e-6, step)
    for angle in angles:
        M = cv2.getRotationMatrix2D(center, float(angle), 1.0)
        rot = cv2.warpAffine(small, M, (sw, sh), flags=cv2.INTER_NEAREST, borderValue=0)
        proj = rot.sum(axis=1).astype(np.float64)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def rotate_image(img: np.ndarray, angle: float, border_value: int = 255) -> np.ndarray:
    if abs(angle) < 0.1:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=border_value)


def trim_outer_margins(ink_mask: np.ndarray, margin_x: float = 0.09, margin_y: float = 0.03) -> Tuple[int, int, int, int]:
    """Exclude outer margins where spiral bindings, punch holes, and desk borders appear."""
    h, w = ink_mask.shape
    mx = int(w * margin_x)
    my = int(h * margin_y)
    return mx, my, w - mx, h - my


def segment_line_boxes(
    ink_mask: np.ndarray,
    min_line_height: int = 16,
    min_line_width: int = 40,
) -> List[Tuple[int, int, int, int]]:
    """
    Segment text lines using a central-region horizontal projection profile with
    peak-and-valley splitting (immune to spiral notebook holes on page edges).
    Returns list of (x1, y1, x2, y2) boxes sorted top-to-bottom.
    """
    h, w = ink_mask.shape
    mx1, my1, mx2, my2 = trim_outer_margins(ink_mask, margin_x=0.09, margin_y=0.03)
    roi = ink_mask[my1:my2, mx1:mx2]

    # Horizontal projection: number of ink pixels per row in the central text area
    proj = (roi > 0).sum(axis=1).astype(np.float32)
    ksize = max(5, int(h * 0.009) | 1)
    smooth = cv2.GaussianBlur(proj.reshape(-1, 1), (1, ksize), 0).ravel()

    nonzero = smooth[smooth > 0]
    if len(nonzero) == 0:
        return []

    # Baseline noise floor (handles residual ruled lines) + peak threshold
    peak_thresh = max(8.0, float(np.percentile(nonzero, 55)) * 0.45)
    valley_thresh = max(3.0, peak_thresh * 0.35)

    # Find local maxima above peak_thresh separated by at least min_line_height
    peaks: List[int] = []
    min_dist = max(min_line_height, int(h * 0.018))
    for y in range(1, len(smooth) - 1):
        if smooth[y] >= peak_thresh and smooth[y] >= smooth[y - 1] and smooth[y] >= smooth[y + 1]:
            if not peaks or (y - peaks[-1]) >= min_dist:
                peaks.append(y)
            elif smooth[y] > smooth[peaks[-1]]:
                peaks[-1] = y

    if not peaks:
        return []

    # Determine split boundaries at the minimum-ink valley between consecutive peaks
    raw_spans: List[Tuple[int, int]] = []
    for i, p in enumerate(peaks):
        if i == 0:
            y_top = p
            while y_top > 0 and smooth[y_top] > valley_thresh:
                y_top -= 1
        else:
            prev_p = peaks[i - 1]
            y_top = prev_p + int(np.argmin(smooth[prev_p : p + 1]))

        if i == len(peaks) - 1:
            y_bot = p
            while y_bot < len(smooth) - 1 and smooth[y_bot] > valley_thresh:
                y_bot += 1
        else:
            next_p = peaks[i + 1]
            y_bot = p + int(np.argmin(smooth[p : next_p + 1]))

        if (y_bot - y_top) >= min_line_height:
            raw_spans.append((y_top, y_bot))

    boxes: List[Tuple[int, int, int, int]] = []
    # Use a slightly wider horizontal window when finding tight x1/x2 so edge letters aren't clipped
    cx1, _, cx2, _ = trim_outer_margins(ink_mask, margin_x=0.04, margin_y=0.03)
    for y1, y2 in raw_spans:
        band_proj = roi[y1:y2, :]
        band_crop = ink_mask[my1 + y1 : my1 + y2, cx1:cx2]
        col_proj = (band_crop > 0).sum(axis=0)
        xs = np.where(col_proj >= 2)[0]
        if len(xs) == 0:
            continue
        x1, x2 = int(xs[0]), int(xs[-1])
        if (x2 - x1) < min_line_width:
            continue

        # Refine tight vertical bounds inside the band
        row_proj = (band_proj > 0).sum(axis=1)
        ys = np.where(row_proj >= 2)[0]
        if len(ys) == 0:
            continue
        ry1 = my1 + y1 + int(ys[0])
        ry2 = my1 + y1 + int(ys[-1])
        rx1 = cx1 + x1
        rx2 = cx1 + x2

        pad_y = max(5, int((ry2 - ry1) * 0.14))
        pad_x = 14
        bx1 = max(0, rx1 - pad_x)
        by1 = max(0, ry1 - pad_y)
        bx2 = min(w, rx2 + pad_x)
        by2 = min(h, ry2 + pad_y)

        if (by2 - by1) >= min_line_height and (bx2 - bx1) >= min_line_width:
            boxes.append((bx1, by1, bx2, by2))

    return boxes


def process_page(
    img_path: Path,
    category: str,
    lines_out_dir: Path,
    debug_out_path: Path | None = None,
) -> List[dict]:
    """Preprocess one page, segment lines, save crops, and return line metadata."""
    bgr = cv2.imread(str(img_path))
    if bgr is None:
        return []

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    norm_gray = normalize_illumination(gray)
    ink_mask = build_ink_mask(norm_gray, suppress_ruled_lines=(category == "paragraph"))

    angle = estimate_skew_angle(ink_mask)
    if abs(angle) >= 0.25:
        norm_gray = rotate_image(norm_gray, angle, border_value=255)
        ink_mask = rotate_image(ink_mask, angle, border_value=0)

    boxes = segment_line_boxes(ink_mask)
    lines_out_dir.mkdir(parents=True, exist_ok=True)

    stem = img_path.stem
    results = []
    for idx, (x1, y1, x2, y2) in enumerate(boxes):
        crop = norm_gray[y1:y2, x1:x2]
        line_name = f"{stem}_L{idx:02d}.png"
        line_path = lines_out_dir / line_name
        cv2.imwrite(str(line_path), crop)
        results.append(
            {
                "line_idx": idx,
                "line_path": str(line_path),
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": x2 - x1,
                "height": y2 - y1,
            }
        )

    if debug_out_path is not None:
        vis = cv2.cvtColor(norm_gray, cv2.COLOR_GRAY2BGR)
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 180, 0), 2)
            cv2.putText(
                vis, f"L{idx:02d}", (x1, max(20, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2,
            )
        debug_out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(debug_out_path), vis)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Segment cleaned pages into single text lines.")
    parser.add_argument("--manifest", type=Path, default=Path("processed_data/manifest.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("processed_data"))
    parser.add_argument("--max-pages", type=int, default=0, help="0 = process all pages")
    parser.add_argument("--debug-limit", type=int, default=10, help="Number of debug overlays per category")
    args = parser.parse_args()

    with args.manifest.open("r", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]

    if args.max_pages > 0:
        rows = rows[: args.max_pages]

    debug_counts = {"math": 0, "paragraph": 0}
    line_records = []

    for i, r in enumerate(rows, 1):
        cat = r["category"]
        clean_path = Path(r["clean_path"])
        lines_dir = args.out_dir / "lines" / cat

        debug_path = None
        if debug_counts.get(cat, 0) < args.debug_limit:
            debug_path = args.out_dir / "debug_overlays" / cat / f"{clean_path.stem}_overlay.jpg"
            debug_counts[cat] = debug_counts.get(cat, 0) + 1

        crops = process_page(clean_path, cat, lines_dir, debug_out_path=debug_path)
        for c in crops:
            line_records.append(
                {
                    "line_id": f"{cat}_{clean_path.stem}_L{c['line_idx']:02d}",
                    "category": cat,
                    "split": r["split"],
                    "writer": r["writer"],
                    "page_path": r["clean_path"],
                    "line_path": c["line_path"],
                    "line_idx": c["line_idx"],
                    "width": c["width"],
                    "height": c["height"],
                    "sample_id": "",
                    "text": "",
                }
            )
        if i % 25 == 0 or i == len(rows):
            print(f"Processed {i}/{len(rows)} pages -> {len(line_records)} lines so far")

    out_csv = args.out_dir / "lines_to_label.csv"
    fieldnames = [
        "line_id", "category", "split", "writer", "page_path",
        "line_path", "line_idx", "width", "height", "sample_id", "text",
    ]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(line_records)

    print(f"Done! Saved {len(line_records)} line entries to {out_csv}")


if __name__ == "__main__":
    main()
