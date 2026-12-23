"""CIFAR-10 adaptation of ma-xu/Rewrite-the-Stars (CVPR 2024)."""

import torch
from torch import nn


MODEL_NAMES = {"multiply": "StarNet-CIFAR10", "add": "StarNet-CIFAR10-Sum",
               "eca": "StarNet-CIFAR10-ECA", "triple": "StarNet-CIFAR10-Triple",
               "triple_eca": "StarNet-CIFAR10-Triple-ECA", "resnet18": "ResNet18-CIFAR10"}


def conv_bn(in_channels, out_channels, kernel_size, stride=1, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
                  padding=kernel_size // 2, groups=groups),
        nn.BatchNorm2d(out_channels),
    )


class ChannelAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False)

    def forward(self, h):
        channels = h.mean(dim=(2, 3)).unsqueeze(1)
        weights = self.conv(channels).squeeze(1).sigmoid()
        return h * weights[:, :, None, None]


class StarBlock(nn.Module):
    def __init__(self, channels, expansion=4, fusion="multiply", *, third_branch=False, eca=False):
        super().__init__()
        if fusion not in ("multiply", "add"):
            raise ValueError(f"Unknown fusion: {fusion}")
        if third_branch and fusion != "multiply":
            raise ValueError("The third projection requires multiplicative fusion.")
        self.fusion = fusion
        hidden = expansion * channels
        self.spatial = conv_bn(channels, channels, 7, groups=channels)
        self.branch1 = nn.Conv2d(channels, hidden, 1)
        self.branch2 = nn.Conv2d(channels, hidden, 1)
        self.activate = nn.ReLU6()
        self.project = conv_bn(hidden, channels, 1)
        self.spatial_out = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.branch3 = nn.Conv2d(channels, hidden, 1) if third_branch else None
        self.attention = ChannelAttention() if eca else None

    def forward(self, x):
        h = self.spatial(x)
        if self.attention is not None:
            h = self.attention(h)
        a, b = self.activate(self.branch1(h)), self.branch2(h)
        fused = a * b if self.fusion == "multiply" else a + b
        if self.branch3 is not None:
            fused = fused * self.branch3(h)
        return x + self.spatial_out(self.project(fused))


class StarNet(nn.Module):
    def __init__(self, fusion="multiply", *, widths=(32, 64, 128, 256),
                 depths=(1, 1, 2, 1), strides=(1, 2, 2, 2), expansion=4,
                 stem_channels=32, num_classes=10, third_branch=False, eca=False):
        super().__init__()
        if not (len(widths) == len(depths) == len(strides) > 0):
            raise ValueError("Each stage needs its width, depth and stride.")
        self.model_config = dict(widths=list(widths), depths=list(depths), strides=list(strides),
                                 expansion=expansion, stem_channels=stem_channels, num_classes=num_classes)
        self.stem = nn.Sequential(conv_bn(3, stem_channels, 3), nn.ReLU6())
        self.stages = nn.ModuleList()
        previous = stem_channels
        for width, depth, stride in zip(widths, depths, strides):
            self.stages.append(nn.Sequential(
                conv_bn(previous, width, 3, stride),
                *(StarBlock(width, expansion, fusion, third_branch=third_branch, eca=eca)
                  for _ in range(depth)),
            ))
            previous = width
        self.norm = nn.BatchNorm2d(previous)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(previous, num_classes)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.head(torch.flatten(self.pool(self.norm(x)), 1))

    @torch.no_grad()
    def check_stage_shapes(self, x):
        """Check the configured widths/strides on a real input in eval mode."""
        height, width = x.shape[-2:]
        x = self.stem(x)
        shapes = []
        for stage, channels, stride in zip(self.stages, self.model_config["widths"],
                                           self.model_config["strides"]):
            height = (height + stride - 1) // stride
            width = (width + stride - 1) // stride
            x = stage(x)
            shape = list(x.shape[1:])
            if shape != [channels, height, width]:
                raise ValueError(f"Unexpected stage output: {shape}, expected {[channels, height, width]}")
            shapes.append(shape)
        return shapes


def build_model(arch, model_config=None):
    if arch not in MODEL_NAMES:
        raise ValueError(f"Unsupported architecture: {arch}")
    if arch == "resnet18":
        from .resnet_cifar import CifarResNet18
        return CifarResNet18(**(model_config or {}))
    return StarNet(fusion="add" if arch == "add" else "multiply",
                   third_branch=arch in ("triple", "triple_eca"), eca=arch in ("eca", "triple_eca"),
                   **(model_config or {}))
