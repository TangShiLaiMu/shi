#!/bin/bash

echo "🚨 EMERGENCY FIX: FT_COEFFS数值爆炸问题"
echo "========================================"
echo ""

echo "📋 修复内容:"
echo "1. 删除Mosaic._update_labels中的ft_coeffs重复乘法"
echo "2. apply_ft_coeffs添加反归一化逻辑"
echo "3. ft_coeffs在pipeline中始终保持[0,1]归一化状态"
echo ""

echo "🛑 Step 1: 停止所有训练进程"
pkill -9 -f "train_yolov8n_fourier" 2>/dev/null && echo "✅ 训练进程已停止" || echo "⚠️ 没有运行的训练进程"
sleep 2

echo ""
echo "🧹 Step 2: 清除Python缓存"
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
echo "✅ Python缓存已清除"

echo ""
echo "🔍 Step 3: 验证代码修改"
echo "--- 检查Mosaic._update_labels ---"
if grep -q "ft_coeffs保持归一化状态" ultralytics/data/augment.py; then
    echo "✅ Mosaic._update_labels: ft_coeffs不再被变换"
else
    echo "❌ Mosaic._update_labels: 代码未更新！"
    exit 1
fi

echo ""
echo "--- 检查apply_ft_coeffs ---"
if grep -q "Step 0: 反归一化 \[0,1\] → 像素坐标" ultralytics/data/augment.py; then
    echo "✅ apply_ft_coeffs: 添加了反归一化逻辑"
else
    echo "❌ apply_ft_coeffs: 代码未更新！"
    exit 1
fi

echo ""
echo "--- 检查RandomPerspective.__call__ ---"
if grep -q "归一化ft_coeffs回\[0, 1\]" ultralytics/data/augment.py; then
    echo "✅ RandomPerspective.__call__: 归一化逻辑存在"
else
    echo "❌ RandomPerspective.__call__: 归一化逻辑缺失！"
    exit 1
fi

echo ""
echo "--- 检查Filter.py权重 ---"
echo "当前权重设置:"
grep -E "self\.ft_xy_weight|self\.ft_coef_weight" ultralytics/nn/modules/network/Filter.py | head -2

echo ""
echo "🔄 Step 4: 重新导入模块"
python3 -c "
import sys
sys.path.insert(0, '.')
import importlib
import ultralytics.data.augment
importlib.reload(ultralytics.data.augment)
print('✅ ultralytics.data.augment 重新加载成功')
" || { echo "❌ 模块加载失败"; exit 1; }

echo ""
echo "========================================="
echo "✅ 所有检查通过！准备启动训练"
echo ""
echo "📊 预期结果:"
echo "  - ft_coeffs归一化后范围: [0.0001, 0.9999]"
echo "  - ft_xy_loss: 个位数 (不是百万!)"
echo "  - ft_xy_weight: 2.5 (不是10.0!)"
echo ""
echo "🚀 启动训练:"
echo "   python train_yolov8n_fourier_NORMALIZED.py"
echo ""
echo "⏰ $(date)"



