import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def generate_heatmap(mask, img, alpha=0.5):
    """
    生成篡改区域热力图（匹配方案2.1节定位可视化需求）
    Args:
        mask: 预测掩码（[H, W]，0~1）
        img: 原始图像（[H, W, 3]，RGB格式）
        alpha: 热力图透明度（0~1）
    Returns:
        heatmap_img: 叠加热力图的图像（[H, W, 3]）
    """
    # 定义热力图颜色映射（红=篡改，蓝=真实）
    colors = [(0, 0, 1), (0, 1, 0), (1, 0, 0)]  # 蓝→绿→红
    n_bins = 100
    cmap = LinearSegmentedColormap.from_list("tamper_cmap", colors, N=n_bins)

    # 生成热力图（缩放至0~255）
    heatmap = cmap(mask)[:, :, :3]  # 去除alpha通道
    heatmap = (heatmap * 255).astype(np.uint8)

    # 叠加原始图像与热力图
    heatmap_img = cv2.addWeighted(img, 1 - alpha, heatmap, alpha, 0)
    return heatmap_img


def save_pdf_report(img_path, pred_label, conf, heatmap_path=None, save_path="./report.pdf"):
    """
    生成PDF检测报告（匹配方案2.1节导出功能）
    Args:
        img_path: 原始图像路径
        pred_label: 预测标签（"authentic"/"tampered"）
        conf: 置信度（0~1，保留3位小数）
        heatmap_path: 热力图路径（PSCC-Net用，ResNet18可为None）
        save_path: PDF保存路径
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.platypus import SimpleDocTemplate, Image, Paragraph, Table
    from reportlab.lib.styles import getSampleStyleSheet

    # 创建PDF文档
    doc = SimpleDocTemplate(save_path, pagesize=A4)
    elements = []
    styles = getSampleStyleSheet()

    # 1. 标题
    title = Paragraph("图像篡改检测报告", styles["Heading1"])
    elements.append(title)

    # 2. 检测结果表格
    data = [
        ["检测项目", "结果"],
        ["预测类别", pred_label],
        ["置信度", f"{conf:.3f}"],
        ["检测模型", "ResNet18（基础）" if heatmap_path is None else "PSCC-Net（进阶）"]
    ]
    table = Table(data, colWidths=[150, 200])
    elements.append(table)

    # 3. 原始图像
    img = Image(img_path, width=300, height=300)
    elements.append(Paragraph("原始图像", styles["Heading2"]))
    elements.append(img)

    # 4. 热力图（仅进阶模型）
    if heatmap_path is not None:
        heatmap = Image(heatmap_path, width=300, height=300)
        elements.append(Paragraph("篡改区域热力图", styles["Heading2"]))
        elements.append(heatmap)

    # 构建PDF
    doc.build(elements)