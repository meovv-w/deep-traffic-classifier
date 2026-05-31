"""模型定义：自定义 CNN + ResNet18 迁移学习"""

import torch
import torch.nn as nn
from torchvision import models


class CustomCNN(nn.Module):
    """
    自定义 CNN 架构
    4 层卷积 + BatchNorm + MaxPool → 全连接分类器
    参数量约 1.2M，适合 CIFAR-10 / 32×32 输入
    """

    def __init__(self, num_classes=10):
        super().__init__()

        self.features = nn.Sequential(
            # Block 1: 3 → 32 channels
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32×16×16

            # Block 2: 32 → 64 channels
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 64×8×8

            # Block 3: 64 → 128 channels
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 128×4×4

            # Block 4: 128 → 256 channels
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # 256×1×1
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.5),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x


def get_resnet18(num_classes=10, freeze_backbone=True):
    """
    ResNet18 迁移学习
    - 冻结除最后全连接层外的所有参数
    - 替换最后的 fc 层为自定义分类头
    """
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

    if freeze_backbone:
        # 冻结所有层
        for param in model.parameters():
            param.requires_grad = False

    # 替换最后的全连接层
    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.3),
        nn.Linear(num_features, num_classes),
    )

    return model


def build_model(model_name="cnn", num_classes=10, freeze_backbone=True):
    """工厂函数：根据名称构建模型"""
    if model_name == "cnn":
        return CustomCNN(num_classes=num_classes)
    elif model_name == "resnet18":
        return get_resnet18(num_classes=num_classes, freeze_backbone=freeze_backbone)
    else:
        raise ValueError(f"未知模型: {model_name}，可选: cnn, resnet18")


def count_parameters(model):
    """统计可训练参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
