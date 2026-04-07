"""
EfficientNet-B0 + YOLO11 目标检测训练脚本

使用 timm EfficientNet-B0 作为骨干，接标准 YOLO11 PAN-FPN + Detect Head。
通过 YAML 配置文件 yolo11-efficientnet.yaml 驱动，完全兼容 Ultralytics YOLO trainer。

依赖安装:
    pip install timm

使用方法:
    python train_efficientnet_yolo11.py           # 开始训练
    python train_efficientnet_yolo11.py --resume  # 断点续训
"""

import sys
import os
import argparse

# ======= 路径配置 =======
_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
_ULTRALYTICS_PATH = os.path.join(_SCRIPT_DIR, "ultralytics-main")
if _ULTRALYTICS_PATH not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_PATH)

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def verify_model():
    """验证模型能否正常构建和前向推断"""
    import torch

    LOGGER.info("=" * 60)
    LOGGER.info("EfficientNet-B0 + YOLO11 模型验证")
    LOGGER.info("=" * 60)

    yaml_path = os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11",
        "yolo11n-efficientnet.yaml"  # 使用 n scale
    )
    # 直接用 YAML 文件名（Ultralytics 会自动找到）
    model = YOLO(os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11",
        "yolo11-efficientnet.yaml"
    ))

    total     = sum(p.numel() for p in model.model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad) / 1e6
    LOGGER.info(f"总参数量:    {total:.2f}M")
    LOGGER.info(f"可训练参数:  {trainable:.2f}M")

    # 前向推断验证
    model.model.eval()
    dummy = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        out = model.model(dummy)

    # Detect head 在推断模式输出 (pred_tensor, [p3,p4,p5])
    if isinstance(out, (tuple, list)):
        first = out[0]
        if hasattr(first, "shape"):
            LOGGER.info(f"预测输出 shape: {first.shape}")
        else:
            LOGGER.info(f"输出类型: {type(out)}, 元素数: {len(out)}")
    LOGGER.info("模型验证通过！")
    LOGGER.info("=" * 60)


def train(args):
    data_yaml = os.path.join(_SCRIPT_DIR, "safe.yaml")
    yaml_path  = os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11",
        "yolo11-efficientnet.yaml"
    )
    save_dir = os.path.join(_SCRIPT_DIR, "runs", "train")

    if args.resume:
        last_pt = os.path.join(save_dir, "efficientnet-b0-yolo11", "weights", "last.pt")
        if os.path.isfile(last_pt):
            LOGGER.info(f"断点续训: {last_pt}")
            model = YOLO(last_pt)
        else:
            LOGGER.warning(f"未找到断点权重 {last_pt}，从头训练")
            model = YOLO(yaml_path)
    else:
        model = YOLO(yaml_path)

    LOGGER.info(f"数据集: {data_yaml}")
    LOGGER.info(f"骨干:   EfficientNet-B0 (timm, ImageNet 预训练)")

    results = model.train(
        data=data_yaml,
        epochs=150,
        imgsz=640,
        batch=16,
        device=0,
        workers=4,
        project=save_dir,
        name="efficientnet-b0-yolo11",
        patience=30,
        # 学习率
        lr0=0.01,
        lrf=0.01,
        warmup_epochs=3,
        warmup_bias_lr=0.1,
        # 数据增强
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.1,
        close_mosaic=20,
        # 优化器
        optimizer="SGD",
        momentum=0.937,
        weight_decay=5e-4,
        # 保存
        save=True,
        save_period=10,
        resume=args.resume,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="EfficientNet-B0 + YOLO11 训练")
    parser.add_argument("--resume", action="store_true", help="从断点续训")
    parser.add_argument("--verify", action="store_true", help="只验证模型，不训练")
    args = parser.parse_args()

    if args.verify:
        verify_model()
    else:
        train(args)


if __name__ == "__main__":
    main()
