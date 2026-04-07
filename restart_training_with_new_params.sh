#!/bin/bash

echo "================================================================================"
echo "🔧 重启训练 - 使用新的TaskAlignedAssigner参数"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

echo ""
echo "📊 参数变化："
echo "  topk: 13 → 20  (大幅增加正样本数量)"
echo "  beta: 4.0 → 2.5 (激进降低置信度阈值)"
echo ""
echo "🎯 目标：解决Recall持续下降问题（1.99% → 1.5%）"
echo ""

# 停止当前训练
echo "步骤1: 停止当前训练..."
pkill -f "train_edgeaware" 2>/dev/null
sleep 2

echo ""
echo "步骤2: 启动新训练..."
echo "================================================================================"

# 重新开始训练
nohup python train_edgeaware_batch8.py > training_new_params.log 2>&1 &

sleep 3

echo ""
echo "✅ 训练已启动（后台运行）"
echo ""
echo "监控命令："
echo "  查看实时日志: tail -f training_new_params.log"
echo "  查看训练状态: bash check_training_status.sh"
echo "  查看诊断信息: grep '🔍' training_new_params.log | tail -20"
echo ""
echo "关键观察点："
echo "  - Epoch 1验证: Recall应该>3%（如果仍<2%说明还需要调整）"
echo "  - Epoch 5验证: Recall应该>10%"
echo "  - Epoch 10验证: Recall应该>20%"
echo ""





