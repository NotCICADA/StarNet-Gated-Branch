import torch
from torch import nn
from torchvision.models.resnet import BasicBlock, ResNet


class CifarResNet18(ResNet):
    def __init__(self, num_classes=10):
        super().__init__(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        self.maxpool = nn.Identity()
        self.model_config = {"num_classes": num_classes}

    @torch.no_grad()
    def check_stage_shapes(self, x):
        h, w = x.shape[-2:]
        x = self.relu(self.bn1(self.conv1(x)))
        shapes = []
        for depth, stage in enumerate((self.layer1, self.layer2, self.layer3, self.layer4)):
            x = stage(x)
            stride = 2**depth
            shape = list(x.shape[1:])
            if shape != [64*stride, (h+stride-1)//stride, (w+stride-1)//stride]:
                raise ValueError(f"unexpected residual stage {depth+1}: {shape}")
            shapes.append(shape)
        return shapes
