import cv2
import numpy as np
import torch
import onnxruntime as ort
from utils.data_loader import TamperDataset  # 复用预处理逻辑


class InferEngine:
    """
    推理引擎（支持ResNet18和PSCC-Net，匹配方案2.1节核心功能）
    """

    def __init__(self, model_type="base", onnx_path=None):
        """
        Args:
            model_type: 模型类型（"base"=ResNet18，"advanced"=PSCC-Net）
            onnx_path: ONNX模型路径（None则用默认路径）
        """
        self.model_type = model_type
        self.input_shape = (512, 512)  # 输入尺寸
        self.mean = [0.485, 0.456, 0.406]  # ImageNet均值
        self.std = [0.229, 0.224, 0.225]  # ImageNet标准差

        # 1. 确定ONNX路径
        if onnx_path is None:
            self.onnx_path = "./pretrained_models/resnet18_best.onnx" if model_type == "base" else "./pretrained_models/pscc_net_best.onnx"
        else:
            self.onnx_path = onnx_path

        # 2. 初始化ONNX Runtime（加速推理，匹配方案3.3节）
        self.ort_session = ort.InferenceSession(self.onnx_path)
        self.input_name = self.ort_session.get_inputs()[0].name
        print(f"=== 初始化{model_type}模型推理引擎（ONNX路径：{self.onnx_path}） ===")

    def preprocess(self, img_path):
        """
        图像预处理（与训练时一致，匹配方案3.1节）
        Args:
            img_path: 图像路径
        Returns:
            input_tensor: 预处理后的输入张量（[1, 3, 512, 512]）
            raw_img: 原始RGB图像（用于热力图叠加）
        """
        # 读取原始图像
        raw_img = cv2.imread(img_path)
        raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)  # BGR→RGB
        raw_img_resized = cv2.resize(raw_img, self.input_shape)  # 缩放至512×512

        # 标准化
        img_norm = (raw_img_resized / 255.0 - self.mean) / self.std  # 归一化→减均值→除标准差
        img_transposed = np.transpose(img_norm, (2, 0, 1))  # HWC→CHW
        input_tensor = np.expand_dims(img_transposed, axis=0).astype(np.float32)  # 加batch维度

        return input_tensor, raw_img_resized

    def infer(self, img_path):
        """
        推理核心
        Args:
            img_path: 图像路径
        Returns:
            result: 推理结果字典（含标签、置信度、热力图）
        """
        # 预处理
        input_tensor, raw_img = self.preprocess(img_path)

        # 推理
        outputs = self.ort_session.run(None, {self.input_name: input_tensor})

        # 解析结果
        if self.model_type == "base":
            # ResNet18：仅分类结果
            cls_preds = outputs[0][0]  # [2]
            class_idx = np.argmax(cls_preds)
            conf = cls_preds[class_idx]
            label = "authentic" if class_idx == 0 else "tampered"
            result = {
                "label": label,
                "confidence": round(conf, 3),
                "heatmap": None,  # 基础模型无热力图
                "raw_img": raw_img
            }
        else:
            # PSCC-Net：分类+定位
            cls_preds = outputs[0][0]  # [2]
            loc_preds = outputs[1][0][0]  # [512, 512]（去除batch和channel维度）
            class_idx = np.argmax(cls_preds)
            conf = cls_preds[class_idx]
            label = "authentic" if class_idx == 0 else "tampered"
            result = {
                "label": label,
                "confidence": round(conf, 3),
                "heatmap": loc_preds,  # 定位掩码（0~1）
                "raw_img": raw_img
            }

        print(f"=== 推理完成 ===")
        print(f"模型类型：{self.model_type}，预测标签：{label}，置信度：{conf:.3f}")
        return result