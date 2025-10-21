import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import time
from utils.data_loader import get_dataloader
from utils.metrics import calculate_accuracy, calculate_f1
from models.resnet18 import ResNet18TamperDetector


# -------------------------- 1. 配置参数（匹配方案3.2/4.1节） --------------------------
class Config:
    data_dir = "./data"  # 数据集根目录
    train_batch_size = 16  # 训练批次大小（方案3.2节）
    val_batch_size = 8  # 验证批次大小
    epochs = 30  # 训练轮次（方案风险应对：默认30轮，可调整）
    lr = 1e-4  # 学习率（方案3.2节：Adam优化器）
    weight_decay = 1e-5  # 权重衰减（防止过拟合）
    device = "cuda" if torch.cuda.is_available() else "cpu"  # 设备（GPU优先）
    save_dir = "./pretrained_models"  # 模型保存目录
    log_dir = "./logs/resnet18"  # 日志目录（TensorBoard）
    pretrained_path = None  # 自定义预训练权重路径（None则用PyTorch Hub）
    early_stop_patience = 5  # 早停策略（5轮无提升则停止）


# 创建保存目录
os.makedirs(Config.save_dir, exist_ok=True)
os.makedirs(Config.log_dir, exist_ok=True)

# -------------------------- 2. 加载数据 --------------------------
print(f"=== 加载数据集（{Config.device}环境） ===")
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
print(f"=== 初始化ResNet18模型 ===")
model = ResNet18TamperDetector(pretrained=True, num_classes=2)
model.load_pretrained(weight_path=Config.pretrained_path)  # 加载预训练权重
model.to(Config.device)  # 移动到GPU/CPU

# 损失函数（二分类交叉熵）
criterion = nn.CrossEntropyLoss()

# 优化器（Adam，匹配方案3.2节）
optimizer = optim.Adam(
    model.parameters(),
    lr=Config.lr,
    weight_decay=Config.weight_decay
)

# 学习率调度器（每10轮衰减为原来的0.1）
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)

# TensorBoard日志
writer = SummaryWriter(Config.log_dir)


# -------------------------- 4. 训练与验证循环 --------------------------
def train_one_epoch(epoch):
    """训练单轮"""
    model.train()  # 训练模式（启用Dropout）
    total_loss = 0.0
    all_preds = []
    all_labels = []

    start_time = time.time()
    for batch_idx, (imgs, labels) in enumerate(train_loader):
        # 数据移动到设备
        imgs = imgs.to(Config.device)
        labels = labels.to(Config.device)

        # 前向传播
        logits, preds = model(imgs)

        # 计算损失
        loss = criterion(logits, labels)

        # 反向传播与优化
        optimizer.zero_grad()  # 清空梯度
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数

        # 累计损失与预测结果
        total_loss += loss.item() * imgs.size(0)  # 乘以批次大小（还原为总损失）
        all_preds.extend(preds.detach().cpu().numpy())  # 保存预测（CPU）
        all_labels.extend(labels.detach().cpu().numpy())  # 保存标签（CPU）

        # 打印批次信息
        if (batch_idx + 1) % 10 == 0:
            print(
                f"Epoch [{epoch + 1}/{Config.epochs}], Batch [{batch_idx + 1}/{len(train_loader)}], Loss: {loss.item():.4f}")

    # 计算单轮指标
    avg_loss = total_loss / len(train_loader.dataset)
    accuracy = calculate_accuracy(np.array(all_preds), np.array(all_labels))
    f1 = calculate_f1(np.array(all_preds), np.array(all_labels))
    end_time = time.time()

    # 日志记录
    print(f"=== Epoch [{epoch + 1}/{Config.epochs}] 训练完成 ===")
    print(f"平均损失：{avg_loss:.4f}，准确率：{accuracy:.4f}，F1分数：{f1:.4f}，耗时：{end_time - start_time:.2f}s")
    writer.add_scalar("Train/Loss", avg_loss, epoch)
    writer.add_scalar("Train/Accuracy", accuracy, epoch)
    writer.add_scalar("Train/F1", f1, epoch)

    return avg_loss, accuracy, f1


def val_one_epoch(epoch):
    """验证单轮"""
    model.eval()  # 验证模式（关闭Dropout）
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():  # 禁用梯度计算（加速）
        for batch_idx, (imgs, labels) in enumerate(val_loader):
            # 数据移动到设备
            imgs = imgs.to(Config.device)
            labels = labels.to(Config.device)

            # 前向传播
            logits, preds = model(imgs)

            # 计算损失
            loss = criterion(logits, labels)

            # 累计损失与预测结果
            total_loss += loss.item() * imgs.size(0)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 计算单轮指标
    avg_loss = total_loss / len(val_loader.dataset)
    accuracy = calculate_accuracy(np.array(all_preds), np.array(all_labels))
    f1 = calculate_f1(np.array(all_preds), np.array(all_labels))

    # 日志记录
    print(f"=== Epoch [{epoch + 1}/{Config.epochs}] 验证完成 ===")
    print(f"平均损失：{avg_loss:.4f}，准确率：{accuracy:.4f}，F1分数：{f1:.4f}")
    writer.add_scalar("Val/Loss", avg_loss, epoch)
    writer.add_scalar("Val/Accuracy", accuracy, epoch)
    writer.add_scalar("Val/F1", f1, epoch)

    return avg_loss, accuracy, f1


# 主训练循环（含早停）
best_val_acc = 0.0  # 最佳验证准确率
early_stop_count = 0  # 早停计数器

print(f"=== 开始训练（共{Config.epochs}轮） ===")
for epoch in range(Config.epochs):
    # 训练
    train_loss, train_acc, train_f1 = train_one_epoch(epoch)

    # 验证
    val_loss, val_acc, val_f1 = val_one_epoch(epoch)

    # 学习率调度
    scheduler.step()

    # 保存最佳模型（匹配方案"输出可复用模型"要求）
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        early_stop_count = 0  # 重置早停计数器
        save_path = os.path.join(Config.save_dir, "resnet18_best.pth")
        torch.save(model.state_dict(), save_path)
        print(f"=== 保存最佳模型（验证准确率：{best_val_acc:.4f}）至 {save_path} ===")
    else:
        early_stop_count += 1
        print(f"=== 早停计数器：{early_stop_count}/{Config.early_stop_patience} ===")

    # 早停判断
    if early_stop_count >= Config.early_stop_patience:
        print(f"=== 早停触发（{Config.early_stop_patience}轮无提升） ===")
        break

# 训练结束
writer.close()
print(f"=== 训练完成 ===")
print(f"最佳验证准确率：{best_val_acc:.4f}（目标≥80%，匹配方案3.4节）")