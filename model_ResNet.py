import torch
import torch.nn as nn
import torch.nn.functional as F
import config


# ==========================================
# 1. Define the Basic Residual Block for ResNet
# ==========================================
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        # Main Path: Two 3x3 Convolution Layers
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)

        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        # Shortcut Connection
        self.shortcut = nn.Sequential()

        # Use a 1x1 convolution to match dimensions when
        # stride != 1 or channel numbers differ
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # Core idea of ResNet: F(x) + x
        out += self.shortcut(x)

        out = F.relu(out)
        return out


# ==========================================
# 2. Define a ResNet Optimized for GTSRB (32x32)
# ==========================================
class TrafficSignNet(nn.Module):  # Keep the class name unchanged for compatibility with main.py
    def __init__(self):
        super(TrafficSignNet, self).__init__()
        self.in_channels = 64

        # Key optimization:
        # Replace the original ResNet 7x7 convolution and max pooling
        # with a 3x3 convolution because GTSRB images are only 32x32.
        # This helps preserve spatial information.
        self.conv1 = nn.Conv2d(
            3,
            64,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False
        )
        self.bn1 = nn.BatchNorm2d(64)

        # Stack residual layers
        # Feature map size decreases while channel depth increases
        self.layer1 = self._make_layer(64, num_blocks=2, stride=1)    # Output: 32x32
        self.layer2 = self._make_layer(128, num_blocks=2, stride=2)   # Output: 16x16
        self.layer3 = self._make_layer(256, num_blocks=2, stride=2)   # Output: 8x8
        self.layer4 = self._make_layer(512, num_blocks=2, stride=2)   # Output: 4x4

        # Global Average Pooling and Final Classification Layer
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, config.NUM_CLASSES)

    def _make_layer(self, out_channels, num_blocks, stride):

        strides = [stride] + [1] * (num_blocks - 1)

        layers = []
        for s in strides:
            layers.append(
                ResidualBlock(
                    self.in_channels,
                    out_channels,
                    s
                )
            )
            self.in_channels = out_channels

        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avg_pool(out)

        # Flatten feature maps into a vector
        out = out.view(out.size(0), -1)

        out = self.fc(out)

        return out