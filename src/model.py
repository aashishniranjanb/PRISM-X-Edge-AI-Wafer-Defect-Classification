import torch
import torch.nn as nn
from .texture_features import extract_texture_features

class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_c, out_c, stride):
        super().__init__()
        self.depthwise = nn.Conv2d(in_c, in_c, 3, stride=stride, padding=1,
                                   groups=in_c, bias=False)
        self.pointwise = nn.Conv2d(in_c, out_c, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(in_c)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.relu(self.bn1(self.depthwise(x)))
        x = self.relu(self.bn2(self.pointwise(x)))
        return x


class PRISMX(nn.Module):
    def __init__(self, num_classes=8, use_texture=True):
        super().__init__()
        self.use_texture = use_texture

        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True)
        )

        self.block1 = DepthwiseSeparableConv(16, 32, 1)
        self.block2 = DepthwiseSeparableConv(32, 64, 2)
        self.block3 = DepthwiseSeparableConv(64, 128, 1)
        self.block4 = DepthwiseSeparableConv(128, 256, 2)

        self.pool = nn.AdaptiveAvgPool2d(1)

        fusion_dim = 256 + 14 if use_texture else 256

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        cnn_feat = self.stem(x)
        cnn_feat = self.block1(cnn_feat)
        cnn_feat = self.block2(cnn_feat)
        cnn_feat = self.block3(cnn_feat)
        cnn_feat = self.block4(cnn_feat)
        cnn_feat = self.pool(cnn_feat).view(x.size(0), -1)

        if self.use_texture:
            texture_batch = []
            for img in x:
                texture_batch.append(extract_texture_features(img))
            texture_feat = torch.stack(texture_batch).to(x.device)
            fused = torch.cat([cnn_feat, texture_feat], dim=1)
        else:
            fused = cnn_feat

        return self.classifier(fused)
