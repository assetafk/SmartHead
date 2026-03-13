from typing import Literal

import torch
from torch import nn
from torchvision import models


class ViolenceClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: Literal["resnet18", "resnet34"] = "resnet18",
        pretrained: bool = True,
        freeze_backbone: bool = False,
        num_classes: int = 2,
    ) -> None:
        super().__init__()

        if backbone_name == "resnet18":
            backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        elif backbone_name == "resnet34":
            backbone = models.resnet34(weights=models.ResNet34_Weights.DEFAULT if pretrained else None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, C, H, W)
        """
        if x.dim() != 5:
            raise ValueError(f"Expected input of shape (B, T, C, H, W), got {tuple(x.shape)}")

        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.backbone(x)  # (B*T, D)
        feats = feats.view(b, t, -1)  # (B, T, D)
        feats = feats.mean(dim=1)  # (B, D)
        logits = self.classifier(feats)  # (B, num_classes)
        return logits

