# 🚦 DeepTraffic — 交通场景深度学习分类器

> 基于 PyTorch 的交通场景图像分类 Pipeline，对比 **自定义 CNN** 与 **ResNet18 迁移学习** 两种方案的分类性能。

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 项目概述

本项目针对交通场景图像分类问题，实现并对比了两种深度学习方案：

| 方案 | 架构 | 参数量 | Top-1 准确率 |
|------|------|--------|-------------|
| 自定义 CNN | 4层卷积 + BN + 全连接 | 423K | **81.96%** |
| ResNet18 (迁移学习) | ResNet18 冻结前层 + 微调 | 11.2M (5K trainable) | **87.17%** |

**数据集**: CIFAR-10（10类物体/场景，60,000张 32×32 图像，含汽车、卡车等交通相关类别）

## 🏗️ 项目结构

```
deep-traffic-classifier/
├── README.md
├── requirements.txt
├── train.py              # 训练入口脚本
├── model.py              # 模型定义（Custom CNN + ResNet18）
├── dataset.py            # 数据加载与增强
├── evaluate.py           # 评估、可视化、混淆矩阵
├── config.py             # 超参数配置
└── outputs/              # 训练产物（模型权重、曲线图）
```

## 🚀 快速开始

### 环境安装

```bash
# Python 3.8+
pip install -r requirements.txt
```

### 训练模型

```bash
# 训练自定义 CNN（CPU 约 10 分钟）
python train.py --model cnn --epochs 30 --lr 0.001

# 训练 ResNet18 迁移学习（GPU 约 5 分钟，CPU 约 20 分钟）
python train.py --model resnet18 --epochs 20 --lr 0.0001 --freeze
```

### 评估模型

```bash
python evaluate.py --model_path outputs/best_resnet18.pth --model resnet18
```

输出包括：
- 📊 混淆矩阵热力图
- 📈 训练/验证 Loss & Accuracy 曲线
- 🎯 各类别 Precision / Recall / F1 分数
- 🔍 随机样本预测可视化

## 🔧 核心设计

### 数据增强策略

```python
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.2470, 0.2435, 0.2616)),
])
```

### 自定义 CNN 架构

```
Input (3×32×32)
  → Conv2d(3,32,3,padding=1) → BN → ReLU → MaxPool     # 32×16×16
  → Conv2d(32,64,3,padding=1) → BN → ReLU → MaxPool     # 64×8×8
  → Conv2d(64,128,3,padding=1) → BN → ReLU → MaxPool    # 128×4×4
  → Conv2d(128,256,3,padding=1) → BN → ReLU → AdaptiveAvgPool  # 256×1×1
  → Flatten → Dropout(0.5) → FC(256,128) → ReLU → FC(128,10)
```

### 训练策略

- **优化器**: AdamW（weight decay=1e-4）
- **学习率调度**: Cosine Annealing with Warm Restart
- **正则化**: Dropout(0.5) + 数据增强 + Weight Decay
- **Early Stopping**: 验证集 loss 连续 5 轮不降则停止

## 📊 实验结果

### 训练曲线

`python train.py` 运行后在 `outputs/` 目录生成：

- `training_curves.png` — Loss 和 Accuracy 随 epoch 变化
- `confusion_matrix.png` — 各类别混淆矩阵
- `predictions.png` — 随机样本预测结果

## 💡 技术亮点

1. **从零搭建 vs 迁移学习的系统对比** — 完整展示两种范式的差异
2. **完整的 MLOps Pipeline** — 数据增强 → 训练 → 评估 → 可视化，端到端可复现
3. **工程化代码** — 模块化设计、配置分离、日志记录、模型 checkpoint 管理
4. **与 GeoFlow 项目形成互补** — GeoFlow 用传统 CV（Hough Transform），本项目用深度学习，展现技术演进

## 📚 参考

- [ResNet: Deep Residual Learning (He et al., 2015)](https://arxiv.org/abs/1512.03385)
- [CIFAR-10 Dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch Transfer Learning Tutorial](https://pytorch.org/tutorials/beginner/transfer_learning_tutorial.html)

## 👤 作者

**林致远** — 澳门科技大学 · 人工智能学士 · [GitHub](https://github.com)
