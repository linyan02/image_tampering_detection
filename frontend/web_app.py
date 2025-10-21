import gradio as gr
import cv2
import numpy as np
from inference_scripts.infer_engine import InferEngine
from utils.visualization import generate_heatmap, save_pdf_report
import os

# 初始化双模型推理引擎
base_engine = InferEngine(model_type="base")  # ResNet18（基础）
advanced_engine = InferEngine(model_type="advanced")  # PSCC-Net（进阶）


def detect_tampering(img_path, model_choice):
    """
    Gradio核心函数：图像篡改检测
    Args:
        img_path: Gradio上传的图像路径
        model_choice: 模型选择（"base"/"advanced"）
    Returns:
        raw_img: 原始图像
        result_str: 检测结果字符串
        heatmap_img: 热力图（进阶模型）/ None（基础模型）
        pdf_path: PDF报告路径
    """
    # 选择推理引擎
    if model_choice == "基础模型（ResNet18）":
        engine = base_engine
    else:
        engine = advanced_engine

    # 推理
    result = engine.infer(img_path)

    # 生成结果字符串
    result_str = f"预测结果：{result['label']}\n置信度：{result['confidence']:.3f}"

    # 生成热力图（仅进阶模型）
    heatmap_img = None
    if result["heatmap"] is not None:
        heatmap_img = generate_heatmap(result["heatmap"], result["raw_img"])
        # 保存热力图（用于PDF）
        heatmap_save_path = "./temp_heatmap.png"
        cv2.imwrite(heatmap_save_path, cv2.cvtColor(heatmap_img, cv2.COLOR_RGB2BGR))

    # 生成PDF报告
    pdf_path = "./detection_report.pdf"
    save_pdf_report(
        img_path=img_path,
        pred_label=result["label"],
        conf=result["confidence"],
        heatmap_path=heatmap_save_path if result["heatmap"] is not None else None,
        save_path=pdf_path
    )

    # 转换原始图像格式（Gradio支持PIL）
    raw_img_pil = cv2.cvtColor(result["raw_img"], cv2.COLOR_RGB2BGR)

    return raw_img_pil, result_str, heatmap_img, pdf_path


# -------------------------- 构建Gradio界面（匹配方案2.1节核心功能） --------------------------
with gr.Blocks(title="图像篡改检测系统") as demo:
    gr.Markdown("# 图像篡改检测系统")
    gr.Markdown("支持「真实/篡改」二分类与篡改区域定位（基于ResNet18/PSCC-Net）")

    with gr.Row():
        # 左侧：输入区
        with gr.Column():
            img_input = gr.Image(
                sources=["upload"],
                type="filepath",
                label="上传图像（支持JPG/PNG）",
                height=300
            )
            model_choice = gr.Radio(
                choices=["基础模型（ResNet18）", "进阶模型（PSCC-Net）"],
                label="选择模型",
                value="基础模型（ResNet18）"
            )
            detect_btn = gr.Button("开始检测", variant="primary")

        # 右侧：输出区
        with gr.Column():
            img_output = gr.Image(label="原始图像", height=300)
            result_output = gr.Textbox(label="检测结果", lines=2)
            heatmap_output = gr.Image(label="篡改区域热力图（仅进阶模型）", height=300, visible=False)
            pdf_output = gr.File(label="下载检测报告（PDF）")


    # 模型选择联动：进阶模型显示热力图，基础模型隐藏
    def toggle_heatmap(model_choice):
        return gr.update(visible=(model_choice == "进阶模型（PSCC-Net）"))


    model_choice.change(toggle_heatmap, inputs=model_choice, outputs=heatmap_output)

    # 检测按钮点击事件
    detect_btn.click(
        fn=detect_tampering,
        inputs=[img_input, model_choice],
        outputs=[img_output, result_output, heatmap_output, pdf_output]
    )

# 启动界面（默认端口7860）
if __name__ == "__main__":
    demo.launch(share=False, server_port=7860)