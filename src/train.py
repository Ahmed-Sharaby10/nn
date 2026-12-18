"""
Phase 5: Classic PyTorch Training & Validation Loop for CRNN + CTC.

Works identically on:
  - Local PC (RTX 3050 4GB) for quick smoke tests
  - Google Colab / Kaggle (T4 / P100 16GB) for full training & ablations
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import CharsetVocab, HandwritingLineDataset, crnn_collate_fn
from src.decode import ctc_beam_search_decode, ctc_greedy_decode
from src.metrics import compute_cer_wer
from src.model import build_model


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    grad_clip: float = 5.0,
) -> float:
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, targets, _widths, target_lengths, _texts, _cats in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=(scaler is not None)):
            log_probs = model(images)  # (T, B, C)
            T, B, _ = log_probs.shape
            input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)

        if not torch.isfinite(loss):
            continue

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.item())
        num_batches += 1

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    vocab: CharsetVocab,
    device: torch.device,
    use_beam_search: bool = False,
    beam_width: int = 10,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    num_batches = 0
    all_refs: List[str] = []
    all_hyps: List[str] = []
    all_cats: List[str] = []

    for images, targets, _widths, target_lengths, texts, cats in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        log_probs = model(images)  # (T, B, C)
        T, B, _ = log_probs.shape
        input_lengths = torch.full((B,), T, dtype=torch.long, device=device)
        loss = criterion(log_probs, targets, input_lengths, target_lengths)
        if torch.isfinite(loss):
            total_loss += float(loss.item())
            num_batches += 1

        if use_beam_search:
            preds = ctc_beam_search_decode(log_probs, vocab, beam_width=beam_width)
        else:
            preds = ctc_greedy_decode(log_probs, vocab)

        all_refs.extend(texts)
        all_hyps.extend(preds)
        all_cats.extend(cats)

    overall = compute_cer_wer(all_refs, all_hyps)
    by_category = {}
    for cat in sorted(set(all_cats)):
        c_refs = [r for r, c in zip(all_refs, all_cats) if c == cat]
        c_hyps = [h for h, c in zip(all_hyps, all_cats) if c == cat]
        by_category[cat] = compute_cer_wer(c_refs, c_hyps)

    return {
        "loss": total_loss / max(num_batches, 1),
        "cer": overall["cer"],
        "wer": overall["wer"],
        "by_category": by_category,
        "samples": list(zip(all_refs[:5], all_hyps[:5])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Classic PyTorch CRNN + CTC.")
    parser.add_argument("--data-csv", type=Path, required=True, help="CSV with line_path, text, split, category")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "resnet34", "scratch"])
    parser.add_argument("--no-pretrained", action="store_true", help="Disable pretrained ResNet weights")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--freeze-epochs", type=int, default=3, help="Epochs to warm up BiLSTM with frozen CNN")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--backbone-lr", type=float, default=2e-4)
    parser.add_argument("--img-height", type=int, default=64)
    parser.add_argument("--max-width", type=int, default=1024)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Optional checkpoint to fine-tune from")
    parser.add_argument("--save-dir", type=Path, default=Path("checkpoints/crnn_run"))
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | Arch: {args.arch} | Pretrained: {not args.no_pretrained}")

    vocab = CharsetVocab()
    train_ds = HandwritingLineDataset(
        args.data_csv, vocab, split="train",
        img_height=args.img_height, max_width=args.max_width,
        augment=(not args.no_augment),
    )
    val_ds = HandwritingLineDataset(
        args.data_csv, vocab, split="val",
        img_height=args.img_height, max_width=args.max_width,
        augment=False,
    )
    print(f"Dataset loaded -> Train: {len(train_ds)} lines | Val: {len(val_ds)} lines | Vocab: {len(vocab)}")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise RuntimeError("Train or Val dataset is empty. Check --data-csv and 'text'/'split' columns.")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=crnn_collate_fn, pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=crnn_collate_fn, pin_memory=(device.type == "cuda"),
    )

    model = build_model(args.arch, num_classes=len(vocab), pretrained=(not args.no_pretrained)).to(device)
    if args.resume is not None and args.resume.exists():
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Loaded weights from {args.resume}")

    criterion = nn.CTCLoss(blank=vocab.blank_idx, zero_infinity=True)

    # Differential learning rate for pretrained CNN backbone vs BiLSTM + classifier
    if hasattr(model, "cnn") and args.arch != "scratch":
        param_groups = [
            {"params": model.cnn.parameters(), "lr": args.backbone_lr},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("cnn.")], "lr": args.lr},
        ]
    else:
        param_groups = [{"params": model.parameters(), "lr": args.lr}]

    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    args.save_dir.mkdir(parents=True, exist_ok=True)
    best_cer = float("inf")
    history = []

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        if hasattr(model, "freeze_backbone") and args.arch != "scratch" and args.freeze_epochs > 0:
            if epoch == 1:
                model.freeze_backbone()
                print(f"[Epoch {epoch}] Backbone frozen for warm-up ({args.freeze_epochs} epochs)")
            elif epoch == args.freeze_epochs + 1:
                model.unfreeze_backbone()
                print(f"[Epoch {epoch}] Backbone UNFROZEN for end-to-end fine-tuning")

        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler=scaler)
        val_metrics = evaluate(model, val_loader, criterion, vocab, device, use_beam_search=False)
        scheduler.step(val_metrics["cer"])
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_cer": val_metrics["cer"],
            "val_wer": val_metrics["wer"],
            "elapsed_sec": round(elapsed, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_metrics['loss']:.4f} | "
            f"Val CER: {val_metrics['cer']*100:.2f}% | Val WER: {val_metrics['wer']*100:.2f}% | "
            f"{elapsed:.1f}s"
        )
        for ref, hyp in val_metrics["samples"][:2]:
            print(f"    GT : {ref}")
            print(f"    PR : {hyp}")

        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            ckpt_path = args.save_dir / "best_crnn.pt"
            torch.save(
                {
                    "epoch": epoch,
                    "arch": args.arch,
                    "charset": "".join(vocab.idx_to_char[1:]),
                    "img_height": args.img_height,
                    "max_width": args.max_width,
                    "val_cer": best_cer,
                    "val_wer": val_metrics["wer"],
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            print(f"    -> Saved new best checkpoint ({best_cer*100:.2f}% CER) to {ckpt_path}")

    (args.save_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Training complete. Best Val CER: {best_cer*100:.2f}%")


if __name__ == "__main__":
    main()
