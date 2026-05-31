"""训练模块 — 支持 Custom CNN 和 ResNet18 迁移学习"""

import os
import sys
import time
import argparse
import json
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR

from config import Config
from dataset import get_dataloaders
from model import build_model, count_parameters


class EarlyStopping:
    """早停机制：验证集 loss 连续 patience 轮不降则停止"""

    def __init__(self, patience=5, min_delta=1e-4):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def step(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """验证集评估"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def save_checkpoint(model, optimizer, epoch, val_acc, path):
    """保存模型 checkpoint"""
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "val_acc": val_acc,
    }, path)


def train(cfg: Config):
    """主训练流程"""
    # 设备
    if cfg.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(cfg.device)

    print(f"🖥️  设备: {device}")
    print(f"📦 模型: {cfg.model}")
    print(f"📊 Epochs: {cfg.epochs}, LR: {cfg.lr}, Batch: {cfg.batch_size}")

    # 数据
    train_loader, test_loader = get_dataloaders(
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        input_size=cfg.input_size,
    )
    print(f"📁 训练集: {len(train_loader.dataset)} 张 | 测试集: {len(test_loader.dataset)} 张")

    # 模型
    model = build_model(
        model_name=cfg.model,
        num_classes=cfg.num_classes,
        freeze_backbone=cfg.freeze_backbone,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(f"🔧 参数量: {total_params:,} 总计 | {trainable_params:,} 可训练")

    # 损失函数 & 优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=cfg.epochs, eta_min=1e-6)

    # 输出目录
    os.makedirs(cfg.output_dir, exist_ok=True)

    # 训练记录
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "lr": []}
    best_val_acc = 0.0
    early_stop = EarlyStopping(patience=cfg.patience, min_delta=cfg.min_delta)

    print(f"\n{'='*60}")
    print(f"🚀 开始训练 [{cfg.model.upper()}]")
    print(f"{'='*60}")

    start_time = time.time()

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.time()

        # 训练
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)

        # 验证
        val_loss, val_acc = evaluate(model, test_loader, criterion, device)

        # 学习率
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        # 记录
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["lr"].append(current_lr)

        epoch_time = time.time() - epoch_start

        # 打印
        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            marker = " ⭐ Best!"
            save_checkpoint(model, optimizer, epoch, val_acc,
                          os.path.join(cfg.output_dir, f"best_{cfg.model}.pth"))

        print(
            f"Epoch [{epoch:3d}/{cfg.epochs}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"LR: {current_lr:.2e} | {epoch_time:.1f}s{marker}"
        )

        # Early stopping
        if early_stop.step(val_loss):
            print(f"\n⏹️  Early stopping at epoch {epoch}")
            break

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"✅ 训练完成！总耗时: {total_time:.1f}s")
    print(f"🏆 最佳验证准确率: {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"📁 模型已保存: {cfg.output_dir}/best_{cfg.model}.pth")
    print(f"{'='*60}")

    # 保存训练历史
    history_path = os.path.join(cfg.output_dir, f"history_{cfg.model}.json")
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"📈 训练历史: {history_path}")

    return history


def parse_args():
    parser = argparse.ArgumentParser(description="DeepTraffic 训练")
    parser.add_argument("--model", type=str, default="cnn", choices=["cnn", "resnet18"])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--freeze", action="store_true", help="冻结 ResNet18 backbone")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    cfg = Config(
        model=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        freeze_backbone=args.freeze,
        output_dir=args.output_dir,
        device=args.device,
    )

    train(cfg)
