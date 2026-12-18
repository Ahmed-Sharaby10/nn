"""
Phase 3: PyTorch Dataset, Character Vocabulary, Handwriting Augmentations,
and Variable-Width CTC Collate Function.
"""

import csv
import random
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


# Default 63-char vocabulary covering all P01-P20 paragraphs and M01-M20 math equations,
# plus missing digits/uppercase letters so unseen test samples never hit OOV.
DEFAULT_CHARSET = (
    " !\"'()*+,-./0123456789:;<=>?"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "abcdefghijklmnopqrstuvwxyz"
)


class CharsetVocab:
    """Maps characters <-> integer indices with index 0 reserved for CTC <blank>."""

    def __init__(self, charset: str = DEFAULT_CHARSET):
        unique_chars = "".join(sorted(set(charset)))
        self.blank_idx = 0
        self.idx_to_char: List[str] = ["<blank>"] + list(unique_chars)
        self.char_to_idx: Dict[str, int] = {
            ch: i for i, ch in enumerate(self.idx_to_char)
        }

    def __len__(self) -> int:
        return len(self.idx_to_char)

    def encode(self, text: str) -> List[int]:
        return [self.char_to_idx[c] for c in text if c in self.char_to_idx]

    def decode_indices(self, indices: Sequence[int]) -> str:
        return "".join(
            self.idx_to_char[i]
            for i in indices
            if 0 < i < len(self.idx_to_char)
        )


def augment_handwriting_line(gray: np.ndarray, p: float = 0.85) -> np.ndarray:
    """
    Handwriting-specific augmentations on a single-line grayscale image (uint8):
      - Mild rotation (-2.5 to +2.5 deg) & horizontal shear/slant
      - Random stroke thickness variation (morphological erosion/dilation)
      - Uneven illumination / contrast & brightness jitter
      - Slight Gaussian noise or blur
    """
    if random.random() > p:
        return gray

    img = gray.copy()
    h, w = img.shape[:2]

    # 1. Mild affine: rotation + slant/shear
    if random.random() < 0.7:
        angle = random.uniform(-2.5, 2.5)
        shear = random.uniform(-0.12, 0.12)
        M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        M[0, 1] += shear
        img = cv2.warpAffine(
            img, M, (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=255,
        )

    # 2. Pen stroke thickness variation (erode = thicker ink, dilate = thinner ink)
    if random.random() < 0.35:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        if random.random() < 0.5:
            img = cv2.erode(img, k, iterations=1)
        else:
            img = cv2.dilate(img, k, iterations=1)

    # 3. Brightness, contrast, and gentle lighting gradient
    if random.random() < 0.7:
        alpha = random.uniform(0.80, 1.20)
        beta = random.uniform(-18, 18)
        img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)

    if random.random() < 0.35:
        grad = np.linspace(
            random.uniform(0.85, 1.0), random.uniform(0.85, 1.0), w, dtype=np.float32
        )
        img = np.clip(img.astype(np.float32) * grad[None, :], 0, 255).astype(np.uint8)

    # 4. Gaussian blur or sensor noise
    if random.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), sigmaX=random.uniform(0.3, 0.9))
    elif random.random() < 0.3:
        noise = np.random.normal(0, random.uniform(2.0, 7.0), img.shape).astype(np.float32)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return img


def resize_keep_aspect(
    gray: np.ndarray, target_height: int = 64, max_width: int = 1024
) -> np.ndarray:
    """Resize line image to fixed height while preserving aspect ratio (clamped to max_width)."""
    h, w = gray.shape[:2]
    scale = target_height / max(h, 1)
    new_w = max(16, min(max_width, int(round(w * scale))))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    return cv2.resize(gray, (new_w, target_height), interpolation=interp)


class HandwritingLineDataset(Dataset):
    """
    PyTorch Dataset for single-line handwriting OCR.
    Reads a CSV with at least columns: line_path, text (and optional split, category).
    """

    def __init__(
        self,
        csv_path: Path,
        vocab: CharsetVocab,
        split: Optional[str] = None,
        category: Optional[str] = None,
        img_height: int = 64,
        max_width: int = 1024,
        augment: bool = False,
        in_channels: int = 3,
    ):
        self.vocab = vocab
        self.img_height = img_height
        self.max_width = max_width
        self.augment = augment
        self.in_channels = in_channels

        self.samples: List[dict] = []
        with Path(csv_path).open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                text = row.get("text", "").strip()
                if not text:
                    continue
                if split is not None and row.get("split") != split:
                    continue
                if category is not None and row.get("category") != category:
                    continue
                if Path(row["line_path"]).exists():
                    self.samples.append(row)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str, str]:
        row = self.samples[idx]
        gray = cv2.imread(row["line_path"], cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise FileNotFoundError(f"Could not read image: {row['line_path']}")

        if self.augment:
            gray = augment_handwriting_line(gray)

        resized = resize_keep_aspect(gray, self.img_height, self.max_width)

        # Normalize to [-1, 1] (or standard ImageNet-friendly range)
        img_f = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        if self.in_channels == 3:
            tensor = torch.from_numpy(np.stack([img_f, img_f, img_f], axis=0))
        else:
            tensor = torch.from_numpy(img_f[None, :, :])

        text = row["text"].strip()
        target = torch.tensor(self.vocab.encode(text), dtype=torch.long)
        category = row.get("category", "unknown")
        return tensor, target, text, category


def crnn_collate_fn(
    batch: List[Tuple[torch.Tensor, torch.Tensor, str, str]],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str], List[str]]:
    """
    Right-pad line images to the maximum width in the batch (using white=1.0 after [-1,1] norm)
    and concatenate targets into a 1D tensor as expected by nn.CTCLoss.
    """
    images, targets, texts, categories = zip(*batch)
    c = images[0].shape[0]
    h = images[0].shape[1]
    widths = [img.shape[2] for img in images]
    max_w = max(widths)
    # Round max_w up to a multiple of 8 for clean CNN downsampling
    max_w = ((max_w + 7) // 8) * 8

    padded = torch.ones((len(images), c, h, max_w), dtype=torch.float32)
    for i, img in enumerate(images):
        padded[i, :, :, : img.shape[2]] = img

    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    concat_targets = torch.cat(targets, dim=0)
    width_tensor = torch.tensor(widths, dtype=torch.long)
    return padded, concat_targets, width_tensor, target_lengths, list(texts), list(categories)
