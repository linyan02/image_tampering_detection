import torch
import torch.nn as nn
from torchvision import models


class ResNet18TamperDetector(nn.Module):
    """
    ResNet18基础模型（二分类：真实/篡改）
    复用PyTorch预训练权重，仅微调最后3层全连接层（匹配方案3.2节）
    """

    def __init__(self, num_classes=2, pretrained=True):
        super().__init__()
        # 1. 加载预训练ResNet18（从PyTorch Hub获取，匹配方案"复用开源基线"要求）
        self.backbone = models.resnet18(pretrained=pretrained)
        if pretrained:
            print("成功加载ResNet18预训练权重（PyTorch Hub）")

        # 2. 修改最后3层全连接层（原ResNet18全连接层：512→1000）
        # 第1层：512→256
        self.backbone.fc = nn.Sequential(
            nn.Linear(self.backbone.fc.in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),  # 防止过拟合
            # 第2层：256→128
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            # 第3层：128→2（二分类）
            nn.Linear(128, num_classes)
        )

        # 3. 分类激活函数（训练时用CrossEntropyLoss，含softmax；推理时单独计算）
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入图像（[batch_size, 3, 512, 512]）
        Returns:
            logits: 未激活的输出（训练用）
            preds: 激活后的预测（推理用，[batch_size, 2]）
        """
        logits = self.backbone(x)
        preds = self.softmax(logits)
        return logits, preds

    def load_pretrained(self, weight_path=None):
        """
        加载预训练权重（支持自定义权重或PyTorch Hub默认权重）
        Args:
            weight_path: 自定义权重路径（None则用PyTorch Hub默认）
        """
        if weight_path is not None and torch.cuda.is_available():
            self.load_state_dict(torch.load(weight_path))
            print(f"成功加载自定义预训练权重：{weight_path}")
        elif weight_path is not None and not torch.cuda.is_available():
            self.load_state_dict(torch.load(weight_path, map_location=torch.device("cpu")))
            print(f"CPU环境：成功加载自定义预训练权重：{weight_path}")
        else:
            print("使用PyTorch Hub默认ResNet18预训练权重")