import numpy as np
from sklearn.metrics import accuracy_score, f1_score


def calculate_accuracy(preds, labels):
    """
    计算准确率（Accuracy），匹配方案3.4节指标
    Args:
        preds: 模型预测结果（[batch_size, 2]，softmax输出）
        labels: 真实标签（[batch_size]）
    Returns:
        accuracy: 准确率（0~1）
    """
    pred_classes = np.argmax(preds, axis=1)  # 取概率最大的类别
    accuracy = accuracy_score(labels, pred_classes)
    return accuracy


def calculate_f1(preds, labels):
    """
    计算F1分数，匹配方案3.4节指标
    Args:
        preds: 模型预测结果
        labels: 真实标签
    Returns:
        f1: F1分数（0~1）
    """
    pred_classes = np.argmax(preds, axis=1)
    f1 = f1_score(labels, pred_classes, average="weighted")  # 加权F1（适配类别不平衡）
    return f1


def calculate_iou(pred_masks, true_masks, threshold=0.5):
    """
    计算交并比（IoU），匹配方案3.4节定位指标（仅PSCC-Net用）
    Args:
        pred_masks: 预测掩码（[batch_size, H, W]，sigmoid输出）
        true_masks: 真实掩码（[batch_size, H, W]）
        threshold: 二值化阈值（默认0.5）
    Returns:
        mean_iou: 平均IoU（0~1）
    """
    # 二值化（预测掩码>阈值为1，否则为0）
    pred_masks_bin = (pred_masks > threshold).astype(np.float32)
    true_masks_bin = true_masks.astype(np.float32)

    # 计算交、并集
    intersection = np.sum(pred_masks_bin * true_masks_bin, axis=(1, 2))  # 交集
    union = np.sum(pred_masks_bin + true_masks_bin, axis=(1, 2)) - intersection  # 并集
    union = np.maximum(union, 1e-6)  # 避免除以0

    # 计算单样本IoU并求平均
    iou_per_sample = intersection / union
    mean_iou = np.mean(iou_per_sample)
    return mean_iou