"""
Small ResNet implementation for Net2Net experiments.

Architecture:
  stem → stage_0 → stage_1 → ... → global_avg_pool → fc

Each stage is an nn.ModuleList of ResBlocks. Using ModuleList (rather than
Sequential) means appending a new block to a stage only adds new keys to the
state dict (e.g. stages.0.2.*) without renumbering the existing ones
(stages.0.0.*, stages.0.1.*). This makes weight transfer from teacher to
student straightforward: copy by key, skip missing keys.
"""
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Basic residual block with two 3x3 convs and a skip connection.

    forward(x) = relu(BN2(conv2(relu(BN1(conv1(x))))) + shortcut(x))

    When stride > 1 or channels change, the shortcut is a 1x1 conv + BN to
    match dimensions; otherwise it is nn.Identity (no parameters).
    """
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_ch)

        if stride != 1 or in_ch != out_ch:
            # Projection shortcut: match spatial size and channel count.
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        # Add skip connection then activate.
        return F.relu(out + self.shortcut(x))


class ResNet(nn.Module):
    """Small ResNet with configurable depth and width.

    Args:
        in_channels:       number of input channels (1 grayscale, 3 RGB)
        num_classes:       number of output classes
        stage_channels:    output channel count for each stage
        blocks_per_stage:  number of ResBlocks per stage

    Spatial downsampling (stride=2) is applied at the first block of every
    stage after stage 0. Global average pooling collapses the spatial dims
    before the final linear layer, so the model works for any image size.
    """
    def __init__(self, in_channels=1, num_classes=10,
                 stage_channels=(64, 128), blocks_per_stage=(2, 2)):
        super().__init__()

        # Stem: single conv + BN + ReLU, no pooling (keeps spatial dims for small images).
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, stage_channels[0], 3, padding=1, bias=False),
            nn.BatchNorm2d(stage_channels[0]),
            nn.ReLU(inplace=True),
        )

        stages = []
        in_ch = stage_channels[0]
        for stage_idx, (out_ch, n_blocks) in enumerate(zip(stage_channels, blocks_per_stage)):
            stage = nn.ModuleList()
            for block_idx in range(n_blocks):
                # Downsample spatially at the first block of every stage after the first.
                stride = 2 if (stage_idx > 0 and block_idx == 0) else 1
                stage.append(ResBlock(in_ch, out_ch, stride))
                in_ch = out_ch  # subsequent blocks in the same stage share in_ch = out_ch
            stages.append(stage)
        self.stages = nn.ModuleList(stages)

        # Global average pool collapses (H, W) to (1, 1) regardless of input resolution.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(stage_channels[-1], num_classes)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                x = block(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.fc(x)
