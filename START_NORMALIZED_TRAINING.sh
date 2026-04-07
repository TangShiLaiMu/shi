#!/bin/bash

cd /root/autodl-tmp/ultralytics-main

echo "🔧 YOLOv8n + Fourier Transform Training (归一化修复版)"
echo "=========================================="
echo ""
echo "修复内容:"
echo "  1. ✅ ft_coeffs归一化循环"
echo "  2. ✅ 数据对齐"
echo "  3. ✅ 仿射变换"
echo "  4. ✅ 调试输出"
echo ""
echo "预期结果:"
echo "  - fourier_targets非零"
echo "  - ft_xy_loss: 0.1-1.0"
echo "  - ft_coef_loss: 0.01-0.1"
echo "  - mAP50: 0.70-0.82+"
echo ""
echo "=========================================="
echo ""

python train_yolov8n_fourier_NORMALIZED.py




