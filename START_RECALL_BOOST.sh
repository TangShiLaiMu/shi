#!/bin/bash

echo "================================================================================"
echo "🎯 启动 Fourier Recall Boost 训练"
echo "================================================================================"

# 步骤1: 清除Python缓存
echo ""
echo "步骤1: 清除Python缓存..."
find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find . -type f -name '*.pyc' -delete 2>/dev/null || true
echo "✅ 缓存已清除"

# 步骤2: 检查修改
echo ""
echo "步骤2: 检查关键修改..."
if grep -q "pred_scores=pred_scores" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ 修改1: pred_scores传递 - 已应用"
else
    echo "❌ 修改1: pred_scores传递 - 未找到"
    exit 1
fi

if grep -q "Hard Sample Mining" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ 修改2: Hard Sample Mining - 已应用"
else
    echo "❌ 修改2: Hard Sample Mining - 未找到"
    exit 1
fi

# 步骤3: 显示配置
echo ""
echo "步骤3: 当前配置..."
echo "   - 训练脚本: train_yolov8n_fourier_NORMALIZED.py"
echo "   - Hard Threshold: 0.6 (可在end_to_end_fourier_loss_improved.py:1150修改)"
echo "   - Fourier权重: ft_xy_weight=10.0, ft_coef_weight=0.4"
echo "   - 数据增强: 已启用"

# 步骤4: 显示预期效果
echo ""
echo "步骤4: 预期效果..."
echo "   📊 Recall: 0.71 → 0.74-0.76 (+3-5%)"
echo "   📊 Precision: 0.70 → 0.70-0.71 (保持)"
echo "   📊 mAP50: 0.721 → 0.740-0.755 (+2-4%)"

# 步骤5: 启动训练
echo ""
echo "步骤5: 启动训练..."
echo "================================================================================"
echo ""

# 确认启动
read -p "是否立即启动训练？ (y/n): " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🚀 启动训练..."
    python train_yolov8n_fourier_NORMALIZED.py
else
    echo "⏸️  训练已取消"
    echo ""
    echo "手动启动命令："
    echo "  python train_yolov8n_fourier_NORMALIZED.py"
fi

echo ""
echo "================================================================================"
echo "📊 观察指标"
echo "================================================================================"
echo ""
echo "1. Hard Sample Mining统计（每50批次）:"
echo "   🎯 [Hard Sample Mining - Batch X]:"
echo "      - 总正样本: XXX"
echo "      - 困难样本 (score < 0.6): XX (XX.X%)"
echo "      → 正常范围: 20-40%"
echo ""
echo "2. 性能提升（训练结束后）:"
echo "   - 检查 results.csv"
echo "   - 对比 results29.csv"
echo "   - 重点关注 Recall 列"
echo ""
echo "📖 详细指南: 查看 RECALL_BOOST_GUIDE.md"
echo "================================================================================"



