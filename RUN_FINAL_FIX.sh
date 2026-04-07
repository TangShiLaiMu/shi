#!/bin/bash
# 🎯 YOLOv8n + Fourier 最终修复版训练启动脚本

echo "================================================================================"
echo "🎯 YOLOv8n + Fourier 最终修复版训练"
echo "================================================================================"
echo ""
echo "🔧 关键修复："
echo "  1. ✅ 添加Tanh激活函数（约束输出到[-1, 1]）"
echo "  2. ✅ 修复actual_term未定义bug"
echo "  3. ✅ 使用真实轮廓.ft文件（18维）"
echo "  4. ✅ 完全禁用数据增强"
echo ""
echo "📊 之前的问题（results18）："
echo "  - 预测范围: [-5.590, 4.414]  ← 无约束！"
echo "  - 目标范围: [-0.256, 0.182]  ← 归一化"
echo "  - mAP50: 0.639 (-11%)        ← 失败"
echo ""
echo "✅ 预期改进："
echo "  - 预测范围: [-1.0, 1.0]      ← Tanh约束"
echo "  - 目标范围: [-0.256, 0.182]  ← 匹配！"
echo "  - mAP50: 0.75-0.80+          ← 成功！🚀"
echo ""
echo "================================================================================"
echo ""

# 切换目录
cd /root/autodl-tmp/ultralytics-main

# 🔥 步骤1：删除cache（重要！）
echo "🔥 步骤1：删除缓存文件..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ 缓存已删除"
echo ""

# 🚀 步骤2：开始训练
echo "🚀 步骤2：开始训练..."
echo ""
python train_yolov8n_fourier_FINAL_FIX.py 2>&1 | tee runs/detect/yolov8n_fourier_FINAL_FIX/output.txt

echo ""
echo "================================================================================"
echo "✅ 训练完成！"
echo "================================================================================"





