"""评估与可视化模块 — 混淆矩阵、分类报告、预测可视化"""

import os
import argparse
import json

import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from sklearn.metrics import (
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay, accuracy_score,
)
from torchvision import transforms

from config import Config
from dataset import get_dataloaders
from model import build_model

# 中文支持
rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "DejaVu Sans"]
rcParams["axes.unicode_minus"] = False


def load_model(model_path, model_name, num_classes=10, device="cpu"):
    """加载训练好的模型"""
    model = build_model(model_name, num_classes=num_classes, freeze_backbone=False)
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def get_predictions(model, loader, device):
    """获取所有预测结果"""
    all_preds = []
    all_labels = []
    all_probs = []
    all_images = []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = torch.softmax(outputs, dim=1)
        _, predicted = outputs.max(1)

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())
        all_images.extend(images.cpu())

    return (
        np.array(all_preds),
        np.array(all_labels),
        np.array(all_probs),
        torch.stack(all_images),
    )


def plot_confusion_matrix(labels, preds, class_names, output_dir):
    """绘制混淆矩阵"""
    cm = confusion_matrix(labels, preds)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", values_format="d", xticks_rotation=45)
    ax.set_title("Confusion Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📊 混淆矩阵: {path}")
    return path


def plot_training_curves(history_path, output_dir):
    """绘制训练曲线"""
    with open(history_path) as f:
        history = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    axes[0].plot(epochs, history["train_loss"], "b-o", label="Train", markersize=3)
    axes[0].plot(epochs, history["val_loss"], "r-o", label="Val", markersize=3)
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, history["train_acc"], "b-o", label="Train", markersize=3)
    axes[1].plot(epochs, history["val_acc"], "r-o", label="Val", markersize=3)
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Learning Rate
    axes[2].plot(epochs, history["lr"], "g-o", markersize=3)
    axes[2].set_title("Learning Rate", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("LR")
    axes[2].set_yscale("log")
    axes[2].grid(True, alpha=0.3)

    plt.suptitle("Training Curves", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📈 训练曲线: {path}")
    return path


def plot_predictions(images, labels, preds, probs, class_names, output_dir, n=16):
    """绘制随机样本预测"""
    indices = np.random.choice(len(images), min(n, len(images)), replace=False)

    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, idx in enumerate(indices):
        row, col = i // 4, i % 4
        ax = axes[row][col]

        # 反归一化显示
        img = images[idx].permute(1, 2, 0).numpy()
        mean = np.array([0.4914, 0.4822, 0.4465])
        std = np.array([0.2470, 0.2435, 0.2616])
        img = img * std + mean
        img = np.clip(img, 0, 1)

        ax.imshow(img)

        true_label = class_names[labels[idx]]
        pred_label = class_names[preds[idx]]
        confidence = probs[idx].max() * 100

        correct = true_label == pred_label
        color = "green" if correct else "red"
        ax.set_title(
            f"T:{true_label} P:{pred_label}\n{confidence:.1f}%",
            fontsize=9, color=color, fontweight="bold",
        )
        ax.axis("off")

    plt.suptitle("Sample Predictions (Green=Correct, Red=Wrong)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "predictions.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"🔍 预测可视化: {path}")
    return path


def plot_class_report(labels, preds, class_names, output_dir):
    """绘制分类报告热力图"""
    report = classification_report(labels, preds, target_names=class_names, output_dict=True)

    metrics = ["precision", "recall", "f1-score"]
    data = np.array([[report[name][m] for m in metrics] for name in class_names])

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(data, cmap="YlOrRd", aspect="auto")

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels([m.capitalize() for m in metrics])
    ax.set_yticks(range(len(class_names)))
    ax.set_yticklabels(class_names)

    for i in range(len(class_names)):
        for j in range(len(metrics)):
            ax.text(j, i, f"{data[i, j]:.3f}", ha="center", va="center",
                   fontsize=10, fontweight="bold")

    plt.colorbar(im, shrink=0.8)
    ax.set_title("Per-Class Classification Report", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(output_dir, "classification_report.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"📋 分类报告: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description="DeepTraffic 评估")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--model", type=str, default="resnet18", choices=["cnn", "resnet18"])
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--batch_size", type=int, default=256)
    args = parser.parse_args()

    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    print(f"🖥️  设备: {device}")
    print(f"📦 加载模型: {args.model_path}")

    # 加载模型
    model = load_model(args.model_path, args.model, cfg.num_classes, device)

    # 加载数据
    _, test_loader = get_dataloaders(batch_size=args.batch_size, num_workers=2)

    # 获取预测
    preds, labels, probs, images = get_predictions(model, test_loader, device)

    # 整体准确率
    acc = accuracy_score(labels, preds)
    print(f"\n🎯 测试集准确率: {acc:.4f} ({acc*100:.2f}%)")

    # 打印分类报告
    print("\n📋 分类报告:")
    print(classification_report(labels, preds, target_names=cfg.class_names))

    # 可视化
    plot_confusion_matrix(labels, preds, cfg.class_names, args.output_dir)
    plot_predictions(images, labels, preds, probs, cfg.class_names, args.output_dir)
    plot_class_report(labels, preds, cfg.class_names, args.output_dir)

    # 如果有训练历史，也画训练曲线
    history_path = os.path.join(args.output_dir, f"history_{args.model}.json")
    if os.path.exists(history_path):
        plot_training_curves(history_path, args.output_dir)

    print(f"\n✅ 评估完成！所有图表已保存到 {args.output_dir}/")


if __name__ == "__main__":
    main()
