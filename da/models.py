import torch
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights
from .data import CLASSES


class DigitsCNN(nn.Module):
    def __init__(self):
        super().__init__()

        def block(a, b):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.blocks = nn.ModuleList([block(3, 32), block(32, 64), block(64, 128)])
        self.embedding = nn.Sequential(nn.Linear(2048, 128), nn.ReLU())
        self.head = nn.Linear(128, 10)
        self.feature_dim = 128

    def features(self, x):
        for b in self.blocks:
            x = b(x)
        return self.embedding(x.flatten(1))

    def representations(self, x):
        out = []
        for b in self.blocks:
            x = b(x)
            out.append(x.mean((2, 3)))
        return out

    def forward(self, x):
        return self.head(self.features(x))

    def frozen(self):
        return list(self.blocks[:2])


class PACSResNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        r = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.blocks = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])
        self.pool = r.avgpool
        self.head = nn.Linear(512, 7)
        self.feature_dim = 512

    def features(self, x):
        x = self.stem(x)
        for b in self.blocks:
            x = b(x)
        return self.pool(x).flatten(1)

    def representations(self, x):
        x = self.stem(x)
        out = []
        for b in self.blocks:
            x = b(x)
            out.append(x.mean((2, 3)))
        return out

    def forward(self, x):
        return self.head(self.features(x))

    def frozen(self):
        return [self.stem, *self.blocks[:3]]


def model(group, cfg, initial=True):
    return DigitsCNN() if group == "digits" else PACSResNet(initial and cfg["pacs_imagenet"])


class GRL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, l):
        ctx.l = l
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.l * grad, None


def domain_head(dim):
    return nn.Sequential(nn.Linear(dim, 128), nn.ReLU(), nn.Linear(128, 2))
