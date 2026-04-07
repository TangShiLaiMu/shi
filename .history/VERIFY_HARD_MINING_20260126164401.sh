#!/bin/bash

echo "================================================================================"
echo "🔍 验证 Hard Sample Mining 是否生效"
echo "================================================================================"

# 步骤1: 检查代码修改
echo ""
echo "步骤1: 检查关键代码是否存在..."

if grep -q "pred_scores=pred_scores" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ 修改1: pred_scores传递 - 已存在"
else
    echo "❌ 修改1: pred_scores传递 - 未找到"
    echo "   需要手动添加！"
    exit 1
fi

if grep -q "Hard Sample Mining" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ 修改2: Hard Sample Mining逻辑 - 已存在"
else
    echo "❌ 修改2: Hard Sample Mining逻辑 - 未找到"
    exit 1
fi

# 步骤2: 清除所有Python缓存
echo ""
echo "步骤2: 清除Python缓存..."
find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
find . -type f -name '*.pyc' -delete 2>/dev/null || true
echo "✅ 缓存已清除"

# 步骤3: 检查训练日志
echo ""
echo "步骤3: 检查是否有Hard Mining的日志输出..."
echo ""
echo "请运行以下命令启动训练，并观察日志："
echo ""
echo "python train_yolov8n_fourier_NORMALIZED.py 2>&1 | tee train_hard_mining.log"
echo ""
echo "然后搜索日志中的关键信息："
echo "  grep 'Hard Sample Mining' train_hard_mining.log"
echo ""
echo "预期输出："
echo "  🎯 [Hard Sample Mining - Batch 1]:"
echo "     - 总正样本: XXX"
echo "     - 困难样本 (score < 0.6): XX (XX.X%)"
echo ""
echo "如果没有此输出，说明代码没有被执行！"
echo ""
echo "================================================================================"
echo "🔍 可能的问题"
echo "================================================================================"
echo ""
echo "1. Python缓存问题："
echo "   → 已清除缓存，重新训练应该使用最新代码"
echo ""
echo "2. pred_scores未传递："
echo "   → 检查训练日志中是否有："
echo "     ⚠️ [Hard Sample Mining] pred_scores未传入，使用所有正样本"
echo "   → 如果有此警告，说明pred_scores参数没有正确传递"
echo ""
echo "3. 使用了错误的loss文件："
echo "   → 检查模型配置是否指向正确的loss文件"
echo ""
echo "================================================================================"

