from typing import Tuple, Literal, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F


def kaiming_init(module: nn.Module):
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)


# -------------------------
# 1) 28×28 1ch backbone
# -------------------------


class LeNet5(nn.Module):
    def __init__(self, num_classes: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=2)  # (N,1,32,32) -> (N,6,32,32)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)                      # (N,6,16,16) -> (N,16,12,12)
        self.fc1 = nn.Linear(16*5*5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)

    def forward(self, x):
        # ensure input is 32x32
        # if x.size(2) != 32 or x.size(3) != 32:
        #     x = F.interpolate(x, size=(32, 32), mode="bilinear", align_corners=False)
        x = torch.tanh(self.conv1(x))
        x = self.pool(x)
        x = torch.tanh(self.conv2(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.tanh(self.fc1(x))
        x = torch.tanh(self.fc2(x))
        x = self.fc3(x)
        return x.squeeze(1)  # (N,)
    

class LeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.BatchNorm2d(6),
            nn.MaxPool2d(2),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(6, 16, kernel_size=5),
            nn.BatchNorm2d(16),
            nn.MaxPool2d(2),
            nn.ReLU(inplace=True)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(16, 120, kernel_size=5),
            nn.ReLU()
        )
        self.fc1 = nn.Sequential(
            nn.Linear(120, 84),
            nn.BatchNorm1d(84),
            nn.ReLU()
        )
        self.fc2 = nn.Sequential(
            nn.Linear(84, 32),
            nn.BatchNorm1d(32),
            nn.ReLU()
        )
        self.fc3 = nn.Linear(32,1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.fc3(x)
        return x
    

class CNNcifar(nn.Module):
    def __init__(self, in_channels: int = 3, width: int = 64, dropout: float = 0.0):
        super().__init__()
        w1, w2, w3 = width, width * 2, width * 4

        # Stem (32x32 유지)
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, w1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w1),
            nn.ReLU(inplace=True),

            nn.Conv2d(w1, w1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w1),
            nn.ReLU(inplace=True),
        )

        # Stage 2 (32 -> 16)
        self.stage2 = nn.Sequential(
            nn.Conv2d(w1, w2, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w2),
            nn.ReLU(inplace=True),

            nn.Conv2d(w2, w2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w2),
            nn.ReLU(inplace=True),
        )

        # Stage 3 (16 -> 8)
        self.stage3 = nn.Sequential(
            nn.Conv2d(w2, w3, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(w3),
            nn.ReLU(inplace=True),

            nn.Conv2d(w3, w3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(w3),
            nn.ReLU(inplace=True),
        )

        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()

        self.head = nn.Sequential(
            nn.Linear(w3, int(w3/4)),
            nn.ReLU(),
            nn.Linear(int(w3/4), 1)
        )
        

        # 기존 초기화 헬퍼 사용 (model.py 내 정의)
        # self.apply(kaiming_init)  # :contentReference[oaicite:1]{index=1}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                 # (N, w1, 32, 32)
        x = self.stage2(x)               # (N, w2, 16, 16)
        x = self.stage3(x)               # (N, w3, 8, 8)
        x = F.adaptive_avg_pool2d(x, 1)  # (N, w3, 1, 1)
        x = torch.flatten(x, 1)          # (N, w3)
        x = self.dropout(x)
        logit = self.head(x)             # (N, 1)
        return logit.squeeze(1)          # (N,)




class ConvNet28(nn.Module):
    """
    Small CNN for 28x28 grayscale (MNIST/USPS/SVHN-resize).
    - 3x3 conv blocks + BN + ReLU
    - 2x downsample (MaxPool)
    - Global Average Pool + Linear to 1 logit
    """
    def __init__(self, in_channels: int = 1, width: int = 64, dropout: float = 0.0):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),

            nn.Conv2d(width, width, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 28 -> 14

            nn.Conv2d(width, width*2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width*2), nn.ReLU(inplace=True),

            nn.Conv2d(width*2, width*2, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(width*2), nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 14 -> 7
        )
        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(width*2, 1, bias=True)

        self.apply(kaiming_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)                  # (N, C, 7, 7)
        h = F.adaptive_avg_pool2d(h, 1)      # (N, C, 1, 1)
        h = torch.flatten(h, 1)              # (N, C)
        h = self.dropout(h)
        logit = self.head(h)                 # (N, 1)
        return logit.squeeze(1)              # (N,)


# -------------------------
# 2) CIFAR-style ResNet-18
# -------------------------

def conv3x3(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)

class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = conv3x3(in_planes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = None
        if stride != 1 or in_planes != planes:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out

class CifarResNet18(nn.Module):
    """
    ResNet-18 adapted for 32x32 (CIFAR family):
    - first conv: 3x3 stride=1 (no maxpool)
    - stages: [2,2,2,2] with strides [1,2,2,2]
    - global average pool + linear to 1 logit
    """
    def __init__(self, in_channels: int = 3, base_width: int = 64, dropout: float = 0.0):
        super().__init__()
        self.in_planes = base_width
        self.conv1 = conv3x3(in_channels, base_width, stride=1)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)

        self.layer1 = self._make_layer(base_width, 2, stride=1)
        self.layer2 = self._make_layer(base_width*2, 2, stride=2)
        self.layer3 = self._make_layer(base_width*4, 2, stride=2)
        self.layer4 = self._make_layer(base_width*8, 2, stride=2)

        self.dropout = nn.Dropout(p=dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Linear(base_width*8, 1, bias=True)

        self.apply(kaiming_init)

    def _make_layer(self, planes, blocks, stride):
        layers = [BasicBlock(self.in_planes, planes, stride)]
        self.in_planes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.in_planes, planes, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logit = self.head(x)          # (N, 1)
        return logit.squeeze(1)       # (N,)


# -------------------------
# Factory
# -------------------------

DatasetName = Literal[
    "mnist", "usps", "svhn",
    "cifar", "cifar10c", "cifarv2", "cinic"
]

def build_model(
    dataset: DatasetName,
    arch: Literal["auto", "convnet28", "resnet18"] = "auto",
    **kwargs
) -> nn.Module:
    """
    dataset: one of {"mnist","usps","svhn","cifar","cifar10c","cifarv2","cinic"`1}
    arch   : "auto" selects ConvNet28 for 28x28 1ch, ResNet18 for 32x32 3ch
    kwargs : forwarded to the chosen model (e.g., dropout=0.1, base_width=64)
    """
    ds = dataset.lower()
    if arch == "auto":
        if ds in {"mnist", "usps", "svhn"}:
            return LeNet(**kwargs)
            # return ConvNet28(in_channels=1, **kwargs)
        elif ds in {"cifar", "cifar10c", "cifarv2", "cinic"}:
            return CNNcifar(in_channels=3, **kwargs)
            # return CifarResNet18(in_channels=3, **kwargs)
        else:
            raise ValueError(f"Unknown dataset '{dataset}'")
        
    elif arch == "lenet5":
        return LeNet5(**kwargs)
    elif arch == "convnet28":
        return ConvNet28(**kwargs)
    elif arch == "resnet18":
        return CifarResNet18(**kwargs)
    else:
        raise ValueError(f"Unknown arch '{arch}'")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
