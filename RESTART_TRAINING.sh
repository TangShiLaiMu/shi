#!/bin/bash

echo "🛑 停止当前训练（如果有）"
echo ""
pkill -f "train_yolov8n_fourier" || echo "没有运行中的训练进程"
echo ""
echo "⏳ 等待3秒..."
sleep 3
echo ""
echo "🚀 启动新训练 (归一化修复版)"
echo "=========================================="
echo ""

cd /root/autodl-tmp/ultralytics-main
bash START_NORMALIZED_TRAINING.sh

