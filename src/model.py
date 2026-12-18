"""
Phase 4: Classic PyTorch CRNN (CNN + BiLSTM + CTC) Models.

Includes:
  1. ResNetCRNN  - Pretrained torchvision ResNet-18/34 backbone + 2-layer BiLSTM + CTC head.
  2. ScratchCRNN - Classic 7-layer VGG-style CNN from scratch + 2-layer BiLSTM + CTC head
                   (for ablation comparison in the Technical Report).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import (
    ResNet18_Weights,
    ResNet34_Weights,
    resnet18,
    resnet34,
)


class ResNetCRNN(nn.Module):
    """
    Pretrained ResNet backbone adapted for horizontal sequence recognition:
      - Input:  (B, 3, H=64, W)
      - CNN:    Downsamples height 64 -> 1 while downsampling width only by 8x (W -> W/8)
      - BiLSTM: 2-layer bidirectional LSTM over horizontal time steps W'
      - Output: Log-probabilities (T=W', B, num_classes) for nn.CTCLoss
    """

    def __init__(
        self,
        num_classes: int,
        backbone: str = "resnet18",
        pretrained: bool = True,
        rnn_hidden: int = 256,
        rnn_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        if backbone == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            net = resnet18(weights=weights)
            cnn_out_channels = 512
        elif backbone == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            net = resnet34(weights=weights)
            cnn_out_channels = 512
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        # Modify layer3 and layer4 strides from (2, 2) -> (2, 1) to preserve horizontal resolution
        net.layer3[0].conv1.stride = (2, 1)
        net.layer3[0].downsample[0].stride = (2, 1)
        net.layer4[0].conv1.stride = (2, 1)
        net.layer4[0].downsample[0].stride = (2, 1)

        self.cnn = nn.Sequential(
            net.conv1,
            net.bn1,
            net.relu,
            net.maxpool,
            net.layer1,
            net.layer2,
            net.layer3,
            net.layer4,
        )
        # Collapse any remaining height dimension to 1 while keeping width W' untouched
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))

        self.rnn = nn.LSTM(
            input_size=cnn_out_channels,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
            batch_first=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def freeze_backbone(self) -> None:
        for p in self.cnn.parameters():
            p.requires_grad = False

    def unfreeze_backbone(self) -> None:
        for p in self.cnn.parameters():
            p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 3, H, W)
        feat = self.cnn(x)                  # (B, C, H', W')
        feat = self.height_pool(feat)       # (B, C, 1, W')
        feat = feat.squeeze(2)              # (B, C, W')
        seq = feat.permute(2, 0, 1)         # (T=W', B, C)
        rnn_out, _ = self.rnn(seq)          # (T, B, 2*rnn_hidden)
        logits = self.classifier(self.dropout(rnn_out))  # (T, B, num_classes)
        return F.log_softmax(logits, dim=2)


class ScratchCRNN(nn.Module):
    """
    Classic Shi et al. (2015) CRNN built from scratch in pure PyTorch.
    Useful as a baseline in the Technical Report to measure the gain from transfer learning.
    """

    def __init__(
        self,
        num_classes: int,
        in_channels: int = 3,
        rnn_hidden: int = 256,
        rnn_layers: int = 2,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.cnn = nn.Sequential(
            # Block 1: (B, C, 64, W) -> (B, 64, 32, W/2)
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: -> (B, 128, 16, W/4)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: -> (B, 256, 8, W/4)
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
            # Block 4: -> (B, 512, 4, W/4)
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),
        )
        self.height_pool = nn.AdaptiveAvgPool2d((1, None))
        self.rnn = nn.LSTM(
            input_size=512,
            hidden_size=rnn_hidden,
            num_layers=rnn_layers,
            bidirectional=True,
            dropout=dropout if rnn_layers > 1 else 0.0,
            batch_first=False,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(rnn_hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.height_pool(self.cnn(x)).squeeze(2)  # (B, 512, W')
        seq = feat.permute(2, 0, 1)                      # (T, B, 512)
        rnn_out, _ = self.rnn(seq)
        logits = self.classifier(self.dropout(rnn_out))
        return F.log_softmax(logits, dim=2)


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    rnn_hidden: int = 256,
    dropout: float = 0.25,
) -> nn.Module:
    if arch in ("resnet18", "resnet34"):
        return ResNetCRNN(
            num_classes=num_classes,
            backbone=arch,
            pretrained=pretrained,
            rnn_hidden=rnn_hidden,
            dropout=dropout,
        )
    if arch == "scratch":
        return ScratchCRNN(
            num_classes=num_classes,
            rnn_hidden=rnn_hidden,
            dropout=dropout,
        )
    raise ValueError(f"Unknown architecture: {arch}")
