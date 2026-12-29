import torch
import torch.nn as nn
from torchvision import models


class SpatialAttentionModule(nn.Module):

    def __init__(self, kernel_size: int = 7):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class FacialLandmarkCNN(nn.Module):
    def __init__(
        self,
        num_outputs: int = 136,
        backbone_name: str = "resnet50",
        pretrained: bool = True,
        dropout_rate: float = 0.3,
        use_spatial_attention: bool = False,
    ):
        super().__init__()
        if backbone_name.lower() != "resnet50":
            raise ValueError("Currently configured for 'resnet50'.")

        self.backbone_name = "resnet50"
        self.use_spatial_attention = use_spatial_attention

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        base = models.resnet50(weights=weights)
        in_features = base.fc.in_features

        self.backbone = nn.Sequential(
            nn.Sequential(base.conv1, base.bn1, base.relu, base.maxpool),
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.spatial_attn = (
            SpatialAttentionModule(kernel_size=7) if use_spatial_attention else nn.Identity()
        )
        self.avgpool = base.avgpool

        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout_rate / 2),
            nn.Linear(256, num_outputs),
            nn.Sigmoid(),
        )

    def freeze_backbone(self, unfreeze_layer4: bool = True):

        for idx, block in enumerate(self.backbone):
            requires_grad = (idx == 4 and unfreeze_layer4)
            for param in block.parameters():
                param.requires_grad = requires_grad

        for module in (self.spatial_attn, self.head):
            for param in module.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.backbone(x)
        x = self.spatial_attn(x)
        x = torch.flatten(self.avgpool(x), 1)
        return self.head(x)
