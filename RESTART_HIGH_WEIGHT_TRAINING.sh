#!/bin/bash

echo "================================================================================"
echo "🛑 停止当前训练并重启（高权重版本V2）"
echo "================================================================================"
echo ""
echo "🔧 已修改的权重（Filter.py源代码）:"
echo "  - ft_xy_weight: 0.1 → 10.0 (提升100倍)"
echo "  - ft_coef_weight: 0.004 → 0.4 (提升100倍)"
echo ""
echo "预期效果："
echo "  ✅ Fourier损失应该从0.01%提升到5-10%"
echo "  ✅ 模型应该能有效学习傅里叶特征"
echo "  ✅ mAP50有望超过0.65+甚至0.72+"
echo "================================================================================"
echo ""

# 确保在正确的目录下
cd /root/autodl-tmp/ultralytics-main

echo "⏸️  尝试停止当前Python进程..."
pkill -f "train_yolov8n_fourier" || echo "没有找到正在运行的训练进程"
sleep 2
echo ""

echo "🗑️  删除labels.cache..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ Cache已清除"
echo ""

echo "🚀 启动新训练（高权重版本V2）..."
python train_yolov8n_fourier_HIGH_WEIGHT_V2.py 2>&1 | tee training_high_weight_v2_output.txt

echo ""
echo "================================================================================"
echo "✅ 训练脚本执行完毕"
echo "   检查 training_high_weight_v2_output.txt 查看结果"
echo "================================================================================"





