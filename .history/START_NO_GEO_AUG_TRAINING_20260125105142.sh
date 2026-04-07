#!/bin/bash

echo "================================================================================"
echo "🎯 启动 YOLOv8n + Fourier (完全禁用几何增强版) 训练"
echo "================================================================================"
echo ""
echo "🔍 核心发现："
echo "  ❌ YOLOv8的RandomPerspective只调整ft_coeffs长度，没有应用仿射变换矩阵M"
echo "  ✅ YOLOv5-FT的random_perspective会正确变换ft_coeffs（ft @ M.T）"
echo ""
echo "  这就是为什么即使加载了真实轮廓数据，性能仍然很差的原因！"
echo "  数据增强破坏了ft_coeffs与实际图像/bbox的对应关系。"
echo ""
echo "🧪 测试方案："
echo "  - 完全禁用所有几何变换（mosaic/mixup/copy_paste/perspective/scale/rotate/flip）"
echo "  - 只保留颜色增强（HSV），不影响轮廓"
echo "  - 验证真实轮廓数据本身是否有效"
echo ""
echo "预期结果："
echo "  如果ft数据有效，mAP50应该至少达到0.65+，接近或超过0.719（YOLOv8n baseline）"
echo "================================================================================"
echo ""

# 确保在正确的目录下
cd /root/autodl-tmp/ultralytics-main

# 步骤1：删除cache（重要！）
echo "🗑️  删除旧的labels.cache文件..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ labels.cache文件已删除。"
echo ""

# 步骤2：开始训练
echo "🚀 启动训练..."
python train_yolov8n_fourier_NO_GEO_AUG.py 2>&1 | tee training_no_geo_aug_output.txt

echo ""
echo "================================================================================"
echo "✅ 训练启动脚本执行完毕。"
echo "   请检查 training_no_geo_aug_output.txt 文件查看训练日志和结果。"
echo "================================================================================"

