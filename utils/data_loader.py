import os
import cv2
import numpy as np
import albumentations as A
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class TamperDataset(Dataset):
    """
    图像篡改检测数据集类
    支持训练/验证模式，自动完成预处理与增强
    """

    def __init__(self, data_dir, phase="train", img_size=512):
        """
        Args:
            data_dir: 数据集根目录（如./data/train）
            phase: 模式（train/val），决定是否启用数据增强
            img_size: 图像统一尺寸（默认512×512，匹配方案要求）
        """
        self.data_dir = data_dir
        self.phase = phase
        self.img_size = img_size
        self.classes = ["authentic", "tampered"]  # 真实=0，篡改=1
        self.img_paths, self.labels = self._load_data()  # 加载图像路径与标签
        self.transform = self._get_transform()  # 获取数据变换 pipeline

    def _load_data(self):
        """加载图像路径与对应标签（0=真实，1=篡改）"""
        img_paths = []
        labels = []
        for label_idx, cls in enumerate(self.classes):
            cls_dir = os.path.join(self.data_dir, cls)
            for img_name in os.listdir(cls_dir):
                if img_name.endswith((".jpg", ".png")):  # 支持方案中的JPG/PNG格式
                    img_paths.append(os.path.join(cls_dir, img_name))
                    labels.append(label_idx)
        return img_paths, labels

    def _get_transform(self):
        """构建数据变换 pipeline（含预处理与增强，匹配方案3.1节）"""
        if self.phase == "train":
            # 训练集：基础增强（翻转+旋转）+ 标准化
            transform = A.Compose([
                A.Resize(height=self.img_size, width=self.img_size),  # 统一尺寸
                A.HorizontalFlip(p=0.5),  # 水平翻转
                A.RandomRotate90(p=0.5),  # 随机旋转（±10°简化为90°，降低复杂度）
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),  # ImageNet标准化
                A.ToTensor()  # 转为Tensor
            ])
        else:
            # 验证集：仅预处理（无增强）
            transform = A.Compose([
                A.Resize(height=self.img_size, width=self.img_size),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                A.ToTensor()
            ])
        return transform

    def __getitem__(self, idx):
        """获取单条数据（图像+标签，PSCC-Net需额外返回掩码）"""
        img_path = self.img_paths[idx]
        label = self.labels[idx]

        # 读取图像（RGB格式）
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # 转换为RGB（OpenCV默认BGR）

        # 应用变换
        img_tensor = self.transform(image=img)["image"]

        # 若为PSCC-Net，需返回掩码（匹配方案3.2节定位需求）
        mask_path = os.path.join("./data/masks", os.path.basename(img_path).replace(".jpg", ".png"))
        if os.path.exists(mask_path):
            mask = cv2.imread(mask_path, 0)  # 灰度掩码（0=背景，255=篡改区域）
            mask = cv2.resize(mask, (self.img_size, self.img_size)) / 255.0  # 归一化
            mask_tensor = transforms.ToTensor()(mask).squeeze(0)  # 转为Tensor（[H,W]）
            return img_tensor, label, mask_tensor

        return img_tensor, label

    def __len__(self):
        """数据集长度"""
        return len(self.img_paths)


def get_dataloader(data_dir, phase="train", batch_size=16, num_workers=4):
    """
    获取DataLoader（批量加载数据，支持多线程）
    Args:
        batch_size: 批次大小（ResNet18=16，PSCC-Net=8，匹配方案3.2节）
        num_workers: 多线程数量
    Returns:
        DataLoader实例
    """
    dataset = TamperDataset(data_dir, phase=phase)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(phase == "train"),  # 训练集打乱，验证集不打乱
        num_workers=num_workers,
        pin_memory=True  # 加速GPU数据传输
    )
    return dataloader