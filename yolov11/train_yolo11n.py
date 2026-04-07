"""
标准 YOLO11n 训练脚本（纯净基线，无 EdgeFusion / FTInfer 改动）

用途：
  作为 yolo11n-Edge-Fourier 的对照组，验证相同超参下标准网络的收敛速度和精度上限。

使用方法：
  cd yolov11
  python train_yolo11n.py

可选：将预训练权重 yolo11n.pt 放到本目录，训练将自动加载以加速收敛。
  下载命令（Linux）：
    wget https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt
"""

import sys
import os

_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
_ULTRALYTICS_PATH = os.path.join(_SCRIPT_DIR, "ultralytics-main")
if _ULTRALYTICS_PATH not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_PATH)

from ultralytics import YOLO

# ===================================================================
# 配置区（按需修改）
# ===================================================================
# 数据集配置：不含 ft_coef，标准训练无需加载傅里叶系数
DATA_YAML  = os.path.join(_SCRIPT_DIR, "safe_baseline.yaml")

# 预训练权重：放到 yolov11/ 目录下自动加载，没有则从零训练
PRETRAINED = os.path.join(_SCRIPT_DIR, "yolo11n.pt")

# ===================================================================
# 创建模型
# ===================================================================
if os.path.isfile(PRETRAINED):
    model = YOLO(PRETRAINED)
    print(f"使用预训练权重: {PRETRAINED}")
else:
    yaml_path = os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11", "yolo11.yaml"
    )
    model = YOLO(yaml_path)
    print(f"未找到预训练权重，从零开始训练: {yaml_path}")
    print(f"建议提前下载 yolo11n.pt 放到本目录，可大幅加速前期收敛。")

# ===================================================================
# 训练（超参与 train_edge_fourier.py 完全一致，便于公平对比）
# ===================================================================
results = model.train(
    data    = DATA_YAML,
    imgsz   = 640,
    epochs  = 150,
    batch   = 16,
    workers = 4,
    device  = "0",

    project = os.path.join(_SCRIPT_DIR, "runs", "train"),
    name    = "yolo11n-baseline",

    # ── 早停 ─────────────────────────────────────────────────────
    # 标准网络收敛比双头模型快，patience=50 足够
    patience    = 50,

    # ── 检查点保存 ───────────────────────────────────────────────
    save        = True,
    save_period = 10,

    # ── 优化器 ──────────────────────────────────────────────────
    optimizer       = "SGD",
    lr0             = 0.01,
    lrf             = 0.01,
    momentum        = 0.937,
    weight_decay    = 0.0005,
    warmup_epochs   = 3.0,
    warmup_momentum = 0.8,
    warmup_bias_lr  = 0.1,
    nbs             = 64,

    # ── 损失权重 ─────────────────────────────────────────────────
    box = 7.5,
    cls = 0.5,
    dfl = 1.5,

    # ── 数据增强 ─────────────────────────────────────────────────
    mosaic       = 1.0,
    mixup        = 0.1,
    copy_paste   = 0.0,
    translate    = 0.1,
    scale        = 0.5,
    degrees      = 0.0,
    shear        = 0.0,
    perspective  = 0.0,
    flipud       = 0.0,
    fliplr       = 0.5,
    hsv_h        = 0.015,
    hsv_s        = 0.7,
    hsv_v        = 0.4,
    erasing      = 0.4,
    close_mosaic = 10,

    # ── 正则化 ───────────────────────────────────────────────────
    label_smoothing = 0.0,
    dropout         = 0.0,

    # ── 验证 / 推理 ──────────────────────────────────────────────
    val     = True,
    iou     = 0.7,
    conf    = 0.001,
    max_det = 300,

    # ── 精度 / 速度 ──────────────────────────────────────────────
    amp      = True,
    fraction = 1.0,

    # ── 日志 / 可视化 ────────────────────────────────────────────
    verbose  = True,
    plots    = True,
    seed     = 0,
    cache    = False,
    exist_ok = True,
)

# ===================================================================
# 结果汇报
# ===================================================================
print()
print("=" * 70)
print("训练完成！")
print("=" * 70)
try:
    mAP5095   = results.results_dict.get("metrics/mAP50-95(B)", 0)
    mAP50     = results.results_dict.get("metrics/mAP50(B)",    0)
    recall    = results.results_dict.get("metrics/recall(B)",   0)
    precision = results.results_dict.get("metrics/precision(B)",0)

    print(f"  mAP50-95 : {mAP5095:.4f}")
    print(f"  mAP50    : {mAP50:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  Precision: {precision:.4f}")
    print()
    print("对比参考（v8 同数据集，从零训练 ~150 epoch）：")
    print("  YOLOv8n baseline              : ~0.30")
    print("  YOLOv8n + Edge-Fourier (best) : ~0.61")
    print(f"  本次 YOLO11n baseline         : {mAP5095:.4f}")
except Exception as e:
    print(f"  无法解析指标: {e}")

print()
print(f"结果目录: {os.path.join(_SCRIPT_DIR, 'runs', 'train', 'yolo11n-baseline')}")
