import torch.nn as nn
from torchvision.models import (
    resnet18,
    resnet50,
    ResNet18_Weights,
    ResNet50_Weights,
)


class ResNetEncoder(nn.Module):
    def __init__(
        self,
        depth=18,
        pretrained=True,
        freeze_encoder=False,
        input_channels=3,
    ):
        super().__init__()

        self.depth = int(depth)
        self.input_channels = int(input_channels)

        if self.input_channels != 3:
            raise ValueError(
                f"ResNetEncoder currently supports input_channels=3, "
                f"but got {self.input_channels}"
            )

        if self.depth == 18:
            weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            backbone = resnet18(weights=weights)
            self.out_channels = [64, 128, 256, 512]

        elif self.depth == 50:
            weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            backbone = resnet50(weights=weights)
            self.out_channels = [256, 512, 1024, 2048]

        else:
            raise ValueError(
                f"Unsupported ResNet depth: {self.depth}. "
                f"Expected 18 or 50."
            )

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        if freeze_encoder:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, x, task_info=None):
        x = self.stem(x)

        c2 = self.layer1(x)   # stride 4
        c3 = self.layer2(c2)  # stride 8
        c4 = self.layer3(c3)  # stride 16
        c5 = self.layer4(c4)  # stride 32

        return [c2, c3, c4, c5]


class ResNet18Encoder(ResNetEncoder):
    def __init__(
        self,
        pretrained=True,
        freeze_encoder=False,
        input_channels=3,
    ):
        super().__init__(
            depth=18,
            pretrained=pretrained,
            freeze_encoder=freeze_encoder,
            input_channels=input_channels,
        )


class ResNet50Encoder(ResNetEncoder):
    def __init__(
        self,
        pretrained=True,
        freeze_encoder=False,
        input_channels=3,
    ):
        super().__init__(
            depth=50,
            pretrained=pretrained,
            freeze_encoder=freeze_encoder,
            input_channels=input_channels,
        )