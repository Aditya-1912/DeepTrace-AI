from pathlib import Path

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from .utils import digest, load_pt

WEIGHTS_SHA = "7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934"


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        blocks = []
        channels = 3
        for out in (32, 64, 128, 256):
            blocks.extend(
                [
                    nn.Conv2d(channels, out, 3, padding=1, bias=False),
                    nn.BatchNorm2d(out),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                ]
            )
            channels = out
        self.features = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build(stage, pretrained=False):
    if stage == "cnn":
        return CNN()
    if stage not in ("frozen", "finetune"):
        raise ValueError("Unknown model stage")
    net = efficientnet_b0(weights=None)
    if pretrained:
        weights = EfficientNet_B0_Weights.IMAGENET1K_V1
        cached = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
        if not cached.exists():
            weights.get_state_dict(progress=True, check_hash=True)
        if digest(cached) != WEIGHTS_SHA:
            raise ValueError("Unexpected ImageNet weight checksum")
        net.load_state_dict(load_pt(cached))
    net.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.classifier[1].in_features, 1))
    net.features.requires_grad_(False)
    if stage == "finetune":
        net.features[-2:].requires_grad_(True)
        for m in net.features.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(False)
    return net


def train_mode(net, stage):
    net.train()
    if stage != "cnn":
        net.features.eval()
        if stage == "finetune":
            net.features[-2:].train()
            for m in net.features.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def counts(model):
    return {
        "parameters": sum(p.numel() for p in model.parameters()),
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
