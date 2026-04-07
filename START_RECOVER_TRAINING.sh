#!/bin/bash
# 🔄 恢复训练启动脚本

echo "================================================================================"
echo "🔄 YOLOv8n + Fourier 恢复训练"
echo "================================================================================"
echo ""
echo "🔧 修复措施:"
echo "  1. ✅ 移除Tanh激活（恢复网络表达能力）"
echo "  2. ✅ 保留颜色增强（hsv_h/s/v）"
echo "  3. ❌ 禁用几何变换（避免破坏ft_coeffs）"
echo ""
echo "📊 性能对比:"
echo "  results18: 0.639 (无Tanh + 全增强)"
echo "  results19: 0.591 (有Tanh + 无增强) ❌"
echo "  RECOVER:   0.65-0.70+ (预期) ✅"
echo ""
echo "💡 关键理解:"
echo "  - 预测范围大是正常的，网络会自己调整"
echo "  - Tanh约束反而限制了表达能力"
echo "  - 真正的问题是数据增强破坏轮廓数据"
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
echo "🚀 开始恢复训练..."
echo ""
python train_yolov8n_fourier_RECOVER.py 2>&1 | tee training_RECOVER_output.txt

echo ""
echo "================================================================================"
echo "✅ 训练完成！"
echo "================================================================================"
echo ""
echo "📊 查看结果:"
echo "  - runs/detect/yolov8n_fourier_RECOVER/results.csv"
echo "  - training_RECOVER_output.txt"
echo ""





