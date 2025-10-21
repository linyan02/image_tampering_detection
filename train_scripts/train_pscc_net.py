import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import time
import numpy as np
from utils.data_loader import get_dataloader
from utils.metrics import calculate_accuracy, calculate_f1, calculate_iou
from models.pscc_net import PSCCNetTamperDetector


# -------------------------- 1. 配置参数（匹配方案3.2/4.1节） --------------------------
class Config:
    data_dir = "./data"  # 数据集根目录
    train_batch_size = 8  # 训练批次大小（方案3.2节：PSCC-Net批次更小）
    val_batch_size = 4  # 验证批次大小
    epochs = 40  # 训练轮次（方案3.2节：12-15小时，对应40轮）
    lr = 5e-5  # 学习率（方案3.2节：SGD优化器）
    momentum = 0.9  # SGD动量
    weight_decay = 1e-5  # 权重衰减
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 设备
    save_dir = "./pretrained_models"  # 模型保存目录
    log_dir = "./logs/pscc_net"  # 日志目录
    pretrained_path = "./pretrained_models/pscc_net_base.pth"  # 开源预训练权重路径
    early_stop_patience = 5  # 早停策略
    alpha = 0.5  # 损失权重（分类损失:定位损失=alpha:(1-alpha)）


# 创建保存目录
os.makedirs(Config.save_dir, exist_ok=True)
os.makedirs(Config.log_dir, exist_ok=True)

# -------------------------- 2. 加载数据（含掩码） --------------------------
print(f"=== 加载数据集（含掩码，{Config.device}环境） ===")
train_loader = get_dataloader(
    data_dir=os.path.join(Config.data_dir, "train"),
    phase="train",
    batch_size=Config.train_batch_size
)
val_loader = get_dataloader(
    data_dir=os.path.join(Config.data_dir, "val"),
    phase="val",
    batch_size=Config.val_batch_size
)
print(f"训练集批次数量：{len(train_loader)}，验证集批次数量：{len(val_loader)}")

# -------------------------- 3. 初始化模型、损失函数、优化器 --------------------------
print(f"=== 初始化PSCC-Net模型 ===")
model = PSCCNetTamperDetector(pretrained=True, num_classes=2, weight_path=Config.pretrained_path)
model.to(Config.device)

# 损失函数（混合损失：分类损失+定位损失，匹配方案3.2节）
cls_criterion = nn.CrossEntropyLoss()  # 分类损失
loc_criterion = nn.BCELoss()  # 定位损失（BCE：二分类交叉熵）

# 优化器（SGD，匹配方案3.2节）
optimizer = optim.SGD(
    model.parameters(),
    lr=Config.lr,
    momentum=Config.momentum,
    weight_decay=Config.weight_decay
)

# 学习率调度器
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)

# TensorBoard日志
writer = SummaryWriter(Config.log_dir)


# -------------------------- 4. 训练与验证循环 --------------------------
def train_one_epoch(epoch):
    """训练单轮"""
    model.train()
    total_cls_loss = 0.0
    total_loc_loss = 0.0
    total_loss = 0.0
    all_cls_preds = []
    all_labels = []
    all_loc_preds = []
    all_masks = []

    start_time = time.time()
    for batch_idx, (imgs, labels, masks) in enumerate(train_loader):
        # 数据移动到设备
        imgs = imgs.to(Config.device)
        labels = labels.to(Config.device)
        masks = masks.to(Config.device).unsqueeze(1)  # 扩展为[batch_size, 1, H, W]

        # 前向传播
        cls_logits, cls_preds, loc_preds = model(imgs)

        # 计算损失
        cls_loss = cls_criterion(cls_logits, labels)
        loc_loss = loc_criterion(loc_preds, masks)
        loss = Config.alpha * cls_loss + (1 - Config.alpha) * loc_loss  # 混合损失

        # 反向传播与优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 累计损失与结果
        total_cls_loss += cls_loss.item() * imgs.size(0)
        total_loc_loss += loc_loss.item() * imgs.size(0)
        total_loss += loss.item() * imgs.size(0)
        all_cls_preds.extend(cls_preds.detach().cpu().numpy())
        all_labels.extend(labels.detach().cpu().numpy())
        all_loc_preds.extend(loc_preds.detach().cpu().numpy())
        all_masks.extend(masks.detach().cpu().numpy())

        # 打印批次信息
        if (batch_idx + 1) % 5 == 0:
            print(f"Epoch [{epoch + 1}/{Config.epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], "
                  f"Cls Loss: {cls_loss.item():.4f}, Loc Loss: {loc_loss.item():.4f}, Total Loss: {loss.item():.4f}")

    # 计算单轮指标
    avg_cls_loss = total_cls_loss / len(train_loader.dataset)
    avg_loc_loss = total_loc_loss / len(train_loader.dataset)
    avg_loss = total_loss / len(train_loader.dataset)
    cls_acc = calculate_accuracy(np.array(all_cls_preds), np.array(all_labels))
    cls_f1 = calculate_f1(np.array(all_cls_preds), np.array(all_labels))
    loc_iou = calculate_iou(np.array(all_loc_preds).squeeze(1), np.array(all_masks).squeeze(1))
    end_time = time.time()

    # 日志记录
    print(f"=== Epoch [{epoch + 1}/{Config.epochs}] 训练完成 ===")
    print(f"平均分类损失：{avg_cls_loss:.4f}，平均定位损失：{avg_loc_loss:.4f}，平均总损失：{avg_loss:.4f}")
    print(f"分类准确率：{cls_acc:.4f}，分类F1：{cls_f1:.4f}，定位IoU：{loc_iou:.4f}，耗时：{end_time - start_time:.2f}s")
    writer.add_scalar("Train/Cls Loss", avg_cls_loss, epoch)
    writer.add_scalar("Train/Loc Loss", avg_loc_loss, epoch)
    writer.add_scalar("Train/Total Loss", avg_loss, epoch)
    writer.add_scalar("Train/Cls Accuracy", cls_acc, epoch)
    writer.add_scalar("Train/Cls F1", cls_f1, epoch)
    writer.add_scalar("Train/Loc IoU", loc_iou, epoch)

    return avg_loss, cls_acc, cls_f1, loc_iou


def val_one_epoch(epoch):
    """验证单轮"""
    model.eval()
    total_cls_loss = 0.0
    total_loc_loss = 0.0
    total_loss = 0.0
    all_cls_preds = []
    all_labels = []
    all_loc_preds = []
    all_masks = []

    with torch.no_grad():
        for batch_idx, (imgs, labels, masks) in enumerate(val_loader):
            # 数据移动到设备
            imgs = imgs.to(Config.device)
            labels = labels.to(Config.device)
            masks = masks.to(Config.device).unsqueeze(1)

            # 前向传播
            cls_logits, cls_preds, loc_preds = model(imgs)

            # 计算损失
            cls_loss = cls_criterion(cls_logits, labels)
            loc_loss = loc_criterion(loc_preds, masks)
            loss = Config.alpha * cls_loss + (1 - Config.alpha) * loc_loss

            # 累计损失与结果
            total_cls_loss += cls_loss.item() * imgs.size(0)
            total_loc_loss += loc_loss.item() * imgs.size(0)
            total_loss += loss.item() * imgs.size(0)
            all_cls_preds.extend(cls_preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_loc_preds.extend(loc_preds.cpu().numpy())
            all_masks.extend(masks.cpu().numpy())

    # 计算单轮指标
    avg_cls_loss = total_cls_loss / len(val_loader.dataset)
    avg_loc_loss = total_loc_loss / len(val_loader.dataset)
    avg_loss = total_loss / len(val_loader.dataset)
    cls_acc = calculate_accuracy(np.array(all_cls_preds), np.array(all_labels))
    cls_f1 = calculate_f1(np.array(all_cls_preds), np.array(all_labels))
    loc_iou = calculate_iou(np.array(all_loc_preds).squeeze(1), np.array(all_masks).squeeze(1))

    # 日志记录
    print(f"=== Epoch [{epoch + 1}/{Config.epochs}] 验证完成 ===")
    print(f"平均分类损失：{avg_cls_loss:.4f}，平均定位损失：{avg_loc_loss:.4f}，平均总损失：{avg_loss:.4f}")
    print(f"分类准确率：{cls_acc:.4f}，分类F1：{cls_f1:.4f}，定位IoU：{loc_iou:.4f}")
    writer.add_scalar("Val/Cls Loss", avg_cls_loss, epoch)
    writer.add_scalar("Val/Loc Loss", avg_loc_loss, epoch)
    writer.add_scalar("Val/Total Loss", avg_loss, epoch)
    writer.add_scalar("Val/Cls Accuracy", cls_acc, epoch)
    writer.add_scalar("Val/Cls F1", cls_f1, epoch)
    writer.add_scalar("Val/Loc IoU", loc_iou, epoch)

    return avg_loss, cls_acc, cls_f1, loc_iou


# 主训练循环（含早停）
best_val_iou = 0.0  # 最佳验证IoU（优先关注定位指标）
early_stop_count = 0

print(f"=== 开始训练（共{Config.epochs}轮） ===")
for epoch in range(Config.epochs):
    # 训练
    train_loss, train_cls_acc, train_cls_f1, train_loc_iou = train_one_epoch(epoch)

    # 验证
    val_loss, val_cls_acc, val_cls_f1, val_loc_iou = val_one_epoch(epoch)

    # 学习率调度
    scheduler.step()

    # 保存最佳模型
    if val_loc_iou > best_val_iou:
        best_val_iou = val_loc_iou
        early_stop_count = 0
        save_path = os.path.join(Config.save_dir, "pscc_net_best.pth")
        torch.save(model.state_dict(), save_path)
        print(f"=== 保存最佳模型（验证IoU：{best_val_iou:.4f}）至 {save_path} ===")
    else:
        early_stop_count += 1
        print(f"=== 早停计数器：{early_stop_count}/{Config.early_stop_patience} ===")

    # 早停判断
    if early_stop_count >= Config.early_stop_patience:
        print(f"=== 早停触发 ===")
        break

# 训练结束
writer.close()
print(f"=== 训练完成 ===")
print(f"最佳验证分类准确率：{val_cls_acc:.4f}（目标≥85%），最佳验证定位IoU：{best_val_iou:.4f}（目标≥0.65%）")
