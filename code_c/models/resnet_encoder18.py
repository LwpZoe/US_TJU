import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


class ResNet18Encoder(nn.Module):
    def __init__(self, pretrained=True, freeze_encoder=False, input_channels=3):
        super().__init__()

        self.input_channels = int(input_channels)

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet18(weights=weights)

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

        self.out_channels = [64, 128, 256, 512]

        if freeze_encoder:
            for p in self.parameters():
                p.requires_grad = False

    def forward(self, x, task_info=None):
        x = self.stem(x)

        c2 = self.layer1(x)   # stride 4
        c3 = self.layer2(c2)  # stride 8
        c4 = self.layer3(c3)  # stride 16
        c5 = self.layer4(c4)  # stride 32

        return [c2, c3, c4, c5]