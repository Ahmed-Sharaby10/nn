"""
Phase 6: End-to-End Inference Pipeline.

Takes a raw handwritten page photo (paragraph or math), runs:
  1. Illumination normalization, deskew, and line segmentation
  2. Trained PyTorch CRNN + CTC decoding (greedy or beam search)
  3. Prints and optionally saves the reconstructed text line-by-line.
"""

import argparse
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch

from src.data_prep.segment_lines import (
    build_ink_mask,
    estimate_skew_angle,
    normalize_illumination,
    rotate_image,
    segment_line_boxes,
)
from src.dataset import CharsetVocab, resize_keep_aspect
from src.decode import ctc_beam_search_decode, ctc_greedy_decode
from src.model import build_model


def load_checkpoint(ckpt_path: Path, device: torch.device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    vocab = CharsetVocab(ckpt["charset"])
    model = build_model(
        arch=ckpt["arch"],
        num_classes=len(vocab),
        pretrained=False,
    ).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, vocab, ckpt


@torch.no_grad()
def predict_line_image(
    gray_crop: np.ndarray,
    model: torch.nn.Module,
    vocab: CharsetVocab,
    device: torch.device,
    img_height: int = 64,
    max_width: int = 1024,
    beam_width: int = 10,
    use_beam_search: bool = True,
) -> str:
    resized = resize_keep_aspect(gray_crop, target_height=img_height, max_width=max_width)
    # Pad width to multiple of 8
    h, w = resized.shape
    pad_w = ((w + 7) // 8) * 8
    canvas = np.full((h, pad_w), 255, dtype=np.uint8)
    canvas[:, :w] = resized

    img_f = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    tensor = torch.from_numpy(np.stack([img_f, img_f, img_f], axis=0)).unsqueeze(0).to(device)

    log_probs = model(tensor)  # (T, 1, C)
    if use_beam_search:
        return ctc_beam_search_decode(log_probs, vocab, beam_width=beam_width)[0]
    return ctc_greedy_decode(log_probs, vocab)[0]


def predict_page(
    image_path: Path,
    ckpt_path: Path,
    category: str = "paragraph",
    use_beam_search: bool = True,
    beam_width: int = 10,
) -> List[str]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, ckpt = load_checkpoint(ckpt_path, device)

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    norm_gray = normalize_illumination(gray)
    ink_mask = build_ink_mask(norm_gray, suppress_ruled_lines=(category == "paragraph"))
    angle = estimate_skew_angle(ink_mask)
    if abs(angle) >= 0.25:
        norm_gray = rotate_image(norm_gray, angle, border_value=255)
        ink_mask = rotate_image(ink_mask, angle, border_value=0)

    boxes = segment_line_boxes(ink_mask)
    lines: List[str] = []
    for x1, y1, x2, y2 in boxes:
        crop = norm_gray[y1:y2, x1:x2]
        pred = predict_line_image(
            crop,
            model,
            vocab,
            device,
            img_height=ckpt.get("img_height", 64),
            max_width=ckpt.get("max_width", 1024),
            beam_width=beam_width,
            use_beam_search=use_beam_search,
        )
        lines.append(pred)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Run end-to-end CRNN OCR on a page image.")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--category", type=str, default="paragraph", choices=["paragraph", "math"])
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of beam search")
    parser.add_argument("--beam-width", type=int, default=10)
    args = parser.parse_args()

    lines = predict_page(
        args.image,
        args.checkpoint,
        category=args.category,
        use_beam_search=(not args.greedy),
        beam_width=args.beam_width,
    )
    print(f"Detected {len(lines)} lines in {args.image}:")
    print("-" * 60)
    for i, text in enumerate(lines, 1):
        print(f"L{i:02d}: {text}")


if __name__ == "__main__":
    main()
