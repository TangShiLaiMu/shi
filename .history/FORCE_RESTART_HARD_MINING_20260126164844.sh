#!/bin/bash

echo "================================================================================"
echo "🚀 强制清除缓存并重启 Hard Sample Mining 训练"
echo "================================================================================"

# 步骤1: 停止所有训练
echo ""
echo "步骤1: 停止现有训练进程..."
pkill -f "train_yolov8n_fourier" || true
sleep 2
echo "✅ 训练进程已停止"

# 步骤2: 深度清除Python缓存
echo ""
echo "步骤2: 深度清除Python缓存..."

# 清除__pycache__
find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
echo "   ✅ 清除 __pycache__"

# 清除.pyc文件
find . -type f -name '*.pyc' -delete 2>/dev/null || true
echo "   ✅ 清除 .pyc 文件"

# 清除.pyo文件
find . -type f -name '*.pyo' -delete 2>/dev/null || true
echo "   ✅ 清除 .pyo 文件"

# 清除pytest缓存
find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true
echo "   ✅ 清除 pytest 缓存"

# 清除旧的runs（可选）
# echo "   清除旧的runs..."
# rm -rf runs/train/yolov8n_fourier_ft_transform* 2>/dev/null || true

echo "✅ 缓存清除完成"

# 步骤3: 验证代码
echo ""
echo "步骤3: 验证 Hard Sample Mining 代码..."

if grep -q "pred_scores=pred_scores" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ pred_scores传递 - 已存在"
else
    echo "❌ pred_scores传递 - 未找到！需要手动修复！"
    exit 1
fi

if grep -q "🎯 \[Hard Sample Mining" ultralytics/utils/end_to_end_fourier_loss_improved.py; then
    echo "✅ Hard Mining打印 - 已存在"
else
    echo "⚠️  Hard Mining打印 - 未找到（但可能正常）"
fi

# 步骤4: 运行诊断
echo ""
echo "步骤4: 运行诊断..."
python diagnose_hard_mining.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 诊断失败！请检查上述输出"
    exit 1
fi

# 步骤5: 启动训练
echo ""
echo "================================================================================"
echo "🚀 启动训练（带日志监控）"
echo "================================================================================"
echo ""

read -p "是否立即启动训练？ (y/n): " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "🚀 启动训练并保存日志..."
    echo ""
    
    # 使用nohup在后台运行，并保存日志
    nohup python train_yolov8n_fourier_NORMALIZED.py > train_hard_mining_$(date +%Y%m%d_%H%M%S).log 2>&1 &
    
    TRAIN_PID=$!
    echo "✅ 训练已启动 (PID: $TRAIN_PID)"
    echo ""
    echo "监控日志："
    echo "  tail -f train_hard_mining_*.log"
    echo ""
    echo "搜索Hard Mining输出："
    echo "  grep 'Hard Sample Mining' train_hard_mining_*.log"
    echo ""
    echo "停止训练："
    echo "  kill $TRAIN_PID"
    echo ""
    
    # 等待几秒然后显示日志
    sleep 5
    echo "📊 训练日志预览（最近20行）："
    echo "--------------------------------------------------------------------------------"
    tail -20 train_hard_mining_*.log | tail -20
    echo "--------------------------------------------------------------------------------"
    echo ""
    echo "如果看到 '🎯 [Hard Sample Mining]' 输出，说明代码生效了！"
    echo "如果没有，说明 pred_scores 未被传递，需要进一步调试。"
else
    echo "⏸️  训练已取消"
    echo ""
    echo "手动启动命令："
    echo "  python train_yolov8n_fourier_NORMALIZED.py 2>&1 | tee train_hard_mining.log"
fi

echo ""
echo "================================================================================"

