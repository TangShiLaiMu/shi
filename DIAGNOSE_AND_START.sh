#!/bin/bash

echo "=========================================="
echo "🔍 诊断当前问题"
echo "=========================================="
echo ""

cd /root/autodl-tmp/ultralytics-main

echo "1. 检查归一化代码是否存在..."
if grep -q "归一化ft_coeffs回\[0, 1\]" ultralytics/data/augment.py; then
    echo "   ✅ 归一化代码已添加"
else
    echo "   ❌ 归一化代码缺失！"
fi
echo ""

echo "2. 检查Filter.py权重..."
grep "ft_xy_weight\|ft_coef_weight" ultralytics/nn/modules/network/Filter.py | head -2
echo ""

echo "3. 停止旧训练..."
pkill -f "train_yolov8n_fourier" && echo "   ✅ 已停止" || echo "   ℹ️ 没有运行中的训练"
echo ""

echo "4. 清除Python缓存..."
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
find . -name "*.pyc" -delete 2>/dev/null || true
echo "   ✅ 缓存已清除"
echo ""

echo "5. 等待3秒..."
sleep 3
echo ""

echo "=========================================="
echo "🚀 启动新训练 (归一化修复版)"
echo "=========================================="
echo ""
echo "预期看到:"
echo "  ✅ [归一化执行] ft_coeffs范围: [xxx, xxx] → 归一化中..."
echo "  ✅ [归一化完成] 结果范围: [0.00xx, 0.99xx]"
echo "  ✅ fourier_targets non-zero > 0"
echo "  ✅ ft_xy_weight: 2.5"
echo ""

python train_yolov8n_fourier_NORMALIZED.py




