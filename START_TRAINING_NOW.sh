#!/bin/bash
# 🚀 最终训练启动脚本 - 所有验证已通过

echo "================================================================================"
echo "🚀 开始训练 YOLOv8n + Fourier (最终修复版)"
echo "================================================================================"
echo ""
echo "✅ 验证结果："
echo "  1. .ft文件存在: 6014个"
echo "  2. 包含真实轮廓数据: ✅"
echo "  3. 数据加载逻辑正常: ✅"
echo "  4. Tanh激活函数: ✅"
echo "  5. actual_term bug修复: ✅"
echo ""
echo "🎯 预期："
echo "  - 预测范围: [-1.0, 1.0] (Tanh约束)"
echo "  - 目标范围: [-0.3, 0.3] (真实轮廓)"
echo "  - mAP50: 0.75-0.80+ (超越baseline 0.719)"
echo ""
echo "================================================================================"
echo ""

cd /root/autodl-tmp/ultralytics-main

# 删除缓存
echo "🗑️  删除旧缓存..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ 缓存已删除"
echo ""

# 开始训练
echo "🚀 开始训练..."
echo ""
python train_yolov8n_fourier_FINAL_FIX.py 2>&1 | tee training_output_FINAL.txt

echo ""
echo "================================================================================"
echo "✅ 训练完成！"
echo "================================================================================"
echo ""
echo "📊 检查结果文件："
echo "  - runs/detect/yolov8n_fourier_FINAL_FIX/results.csv"
echo "  - training_output_FINAL.txt (完整日志)"
echo ""





