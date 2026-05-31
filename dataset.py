"""数据加载与增强模块"""

import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_transforms(input_size=32, is_train=True):
    """获取数据增强管线"""
    # CIFAR-10 的统计量
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    if is_train:
        return transforms.Compose([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomCrop(input_size, padding=4),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.1),
            transforms.RandomRotation(15),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        return transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])


def get_dataloaders(batch_size=128, num_workers=2, input_size=32):
    """加载 CIFAR-10 训练集和测试集"""
    train_dataset = datasets.CIFAR10(
        root="./data", train=True, download=True,
        transform=get_transforms(input_size, is_train=True),
    )
    test_dataset = datasets.CIFAR10(
        root="./data", train=False, download=True,
        transform=get_transforms(input_size, is_train=False),
    )

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True,
    )

    return train_loader, test_loader
