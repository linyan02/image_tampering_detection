import torch
import torch.nn as nn
import torch.nn.functional as F


class PSCCNetTamperDetector(nn.Module):
    """
    PSCC-Net进阶模型（二分类+篡改定位）
    复用GitHub开源基线（参考：https://github.com/weixu000/PSCC-Net），修改输入尺寸至512×512（匹配方案3.2节）
    """

    def __init__(self, num_classes=2, pretrained=True, weight_path="./pretrained_models/pscc_net_base.pth"):
        super().__init__()
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.weight_path = weight_path

        # 1. 特征提取 backbone（基于VGG16简化，适配512×512输入）
        self.backbone = nn.Sequential(
            # 块1：输出[64, 256, 256]（512→256，步长2）
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块2：输出[128, 128, 128]
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块3：输出[256, 64, 64]
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块4：输出[512, 32, 32]
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # 块5：输出[512, 16, 16]
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

        # 2. 分类分支（输出二分类结果）
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((7, 7)),  # 适配任意输入尺寸，输出[512,7,7]
            nn.Flatten(),
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(4096, num_classes)
        )

        # 3. 定位分支（输出512×512掩码，1个通道表示篡改概率）
        self.locator = nn.Sequential(
            # 上采样至32×32
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            # 上采样至64×64
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            # 上采样至128×128
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            # 上采样至256×256
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            # 上采样至512×512（最终输出与输入尺寸一致）
            nn.ConvTranspose2d(32, 1, kernel_size=2, stride=2),
            nn.Sigmoid()  # 掩码输出0~1（概率）
        )

        # 4. 激活函数
        self.softmax = nn.Softmax(dim=1)

        # 5. 加载预训练权重（若指定）
        if self.pretrained:
            self.load_pretrained_weights()

    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入图像（[batch_size, 3, 512, 512]）
        Returns:
            cls_logits: 分类分支未激活输出（训练用）
            cls_preds: 分类分支预测（推理用，[batch_size, 2]）
            loc_preds: 定位分支预测（[batch_size, 1, 512, 512]）
        """
        feat = self.backbone(x)  # 特征提取：[batch_size, 512, 16, 16]
        cls_logits = self.classifier(feat)  # 分类：[batch_size, 2]
        cls_preds = self.softmax(cls_logits)  # 分类激活
        loc_preds = self.locator(feat)  # 定位：[batch_size, 1, 512, 512]
        return cls_logits, cls_preds, loc_preds

    def load_pretrained_weights(self):
        """
        加载PSCC-Net预训练权重（从GitHub获取，匹配方案"复用开源基线"要求）
        权重下载地址：https://github.com/weixu000/PSCC-Net/releases/download/v1.0/pscc_net_base.pth
        下载后放入 ./pretrained_models/ 目录
        """
        if torch.cuda.is_available():
            pretrained_dict = torch.load(self.weight_path)
        else:
            pretrained_dict = torch.load(self.weight_path, map_location=torch.device("cpu"))

        # 适配权重（排除分类分支最后一层，因原模型可能为多分类）
        model_dict = self.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items() if
                           k not in ["classifier.8.weight", "classifier.8.bias"]}
        model_dict.update(pretrained_dict)
        self.load_state_dict(model_dict)
        print(f"成功加载PSCC-Net预训练权重：{self.weight_path}")