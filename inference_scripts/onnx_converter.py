import torch
from models.resnet18 import ResNet18TamperDetector
from models.pscc_net import PSCCNetTamperDetector

# 配置
device = "cuda" if torch.cuda.is_available() else "cpu"
resnet18_pth_path = "./pretrained_models/resnet18_best.pth"  # 训练好的ResNet18权重
pscc_net_pth_path = "./pretrained_models/pscc_net_best.pth"  # 训练好的PSCC-Net权重
resnet18_onnx_path = "./pretrained_models/resnet18_best.onnx"  # 输出ONNX路径
pscc_net_onnx_path = "./pretrained_models/pscc_net_best.onnx"  # 输出ONNX路径
input_shape = (1, 3, 512, 512)  # 输入形状：[batch_size, 3, H, W]


def convert_to_onnx(model, input_shape, onnx_path):
    """
    将PyTorch模型转为ONNX格式（加速推理，匹配方案3.3节ONNX Runtime要求）
    Args:
        model: PyTorch模型
        input_shape: 输入形状
        onnx_path: ONNX保存路径
    """
    # 构建输入张量（随机值，仅用于确定模型结构）
    dummy_input = torch.randn(input_shape).to(device)

    # 设为评估模式
    model.eval()

    # 导出ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],  # 输入名称
        output_names=["output"],  # 输出名称（ResNet18: preds; PSCC-Net: cls_preds, loc_preds）
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},  # 动态批次大小
        opset_version=11  # ONNX版本（兼容ONNX Runtime）
    )
    print(f"成功导出ONNX模型至：{onnx_path}")


# -------------------------- 转换ResNet18 --------------------------
print("=== 转换ResNet18模型 ===")
resnet18_model = ResNet18TamperDetector(num_classes=2)
resnet18_model.load_state_dict(torch.load(resnet18_pth_path, map_location=device))
resnet18_model.to(device)


# ResNet18输出仅需preds，修改forward简化输出
def resnet18_forward_wrapper(x):
    _, preds = resnet18_model(x)
    return preds


resnet18_model.forward = resnet18_forward_wrapper
convert_to_onnx(resnet18_model, input_shape, resnet18_onnx_path)

# -------------------------- 转换PSCC-Net --------------------------
print("=== 转换PSCC-Net模型 ===")
pscc_net_model = PSCCNetTamperDetector(num_classes=2)
pscc_net_model.load_state_dict(torch.load(pscc_net_pth_path, map_location=device))
pscc_net_model.to(device)


# PSCC-Net输出cls_preds和loc_preds
def pscc_net_forward_wrapper(x):
    _, cls_preds, loc_preds = pscc_net_model(x)
    return cls_preds, loc_preds


pscc_net_model.forward = pscc_net_forward_wrapper
convert_to_onnx(pscc_net_model, input_shape, pscc_net_onnx_path)