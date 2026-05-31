"""DeepTraffic 超参数配置"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Config:
    # 数据
    dataset: str = "cifar10"
    num_classes: int = 10
    input_size: int = 32
    in_channels: int = 3

    # 训练
    model: str = "cnn"           # "cnn" 或 "resnet18"
    epochs: int = 30
    batch_size: int = 128
    lr: float = 0.001
    weight_decay: float = 1e-4
    freeze_backbone: bool = True  # ResNet18 迁移学习时冻结前层

    # LR 调度
    scheduler: str = "cosine"    # "cosine" 或 "step"
    step_size: int = 10
    step_gamma: float = 0.1
    warmup_epochs: int = 3

    # Early Stopping
    patience: int = 5
    min_delta: float = 1e-4

    # 设备
    device: str = "auto"         # "auto", "cuda", "cpu"
    num_workers: int = 2

    # 输出
    output_dir: str = "outputs"

    # 类别名称（CIFAR-10）
    class_names: List[str] = field(default_factory=lambda: [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck",
    ])
