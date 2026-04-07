#!/bin/bash

echo "================================================================================"
echo "🔍 检查EdgeAware训练状态"
echo "================================================================================"

LOG_FILE="/root/autodl-tmp/ultralytics-main/training.log"

# 检查训练是否在运行
if ps aux | grep -q "[p]ython.*train_edgeaware"; then
    echo "✅ 训练正在运行"
    echo ""
else
    echo "⚠️  训练未运行"
    echo ""
    exit 0
fi

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 最新诊断信息"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 如果有日志文件
if [ -f "$LOG_FILE" ]; then
    echo ""
    echo "【最近的训练诊断】"
    echo "────────────────────────────────────────"
    grep "训练诊断" "$LOG_FILE" | tail -n 1
    grep "损失值:" "$LOG_FILE" | tail -n 1
    grep "GSCNN梯度" "$LOG_FILE" | tail -n 1
    
    echo ""
    echo "【最近的GSCNN诊断】"
    echo "────────────────────────────────────────"
    grep "GSCNN诊断" "$LOG_FILE" | tail -n 1
    grep "输入shape:" "$LOG_FILE" | tail -n 1
    grep "输入范围:" "$LOG_FILE" | tail -n 1
    grep "输出范围:" "$LOG_FILE" | tail -n 1
    grep "可以接收梯度\|不需要梯度" "$LOG_FILE" | tail -n 1
    
    echo ""
    echo "【最近的验证诊断】"
    echo "────────────────────────────────────────"
    grep "验证诊断" "$LOG_FILE" | tail -n 1
    grep "Precision:" "$LOG_FILE" | tail -n 1
    grep "Recall:" "$LOG_FILE" | tail -n 1
    grep "mAP50:" "$LOG_FILE" | tail -n 1
    
    echo ""
    echo "【所有警告】"
    echo "────────────────────────────────────────"
    grep "⚠️\|❌" "$LOG_FILE" | tail -n 5
    
    echo ""
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo "💡 提示"
    echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
    echo ""
    echo "查看完整日志: tail -f $LOG_FILE"
    echo "查看所有诊断: grep '🔍' $LOG_FILE"
    echo "查看所有警告: grep '⚠️' $LOG_FILE"
    echo "停止训练: pkill -f 'python.*train_edgeaware'"
    echo ""
else
    echo "⚠️  未找到日志文件: $LOG_FILE"
    echo ""
    echo "可能原因:"
    echo "  1. 训练刚刚启动，还没有输出"
    echo "  2. 训练在前台运行（直接查看终端输出）"
    echo "  3. 日志文件路径不同"
    echo ""
fi





