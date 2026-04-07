#!/bin/bash
################################################################################
# 🧪 快速测试 Hard Mining 调试版
################################################################################

echo "======================================================================"
echo "🧪 Quick Test: Hard Mining Debug"
echo "======================================================================"

# 停止旧进程
pkill -f "train_test_hard_mining" || true
sleep 1

# 删除旧日志
rm -f test_hard_mining_*.log

# 运行测试
echo "🚀 Starting test..."
nohup python train_test_hard_mining.py > test_hard_mining_$(date +%Y%m%d_%H%M%S).log 2>&1 &
PID=$!

echo "✅ Test started (PID: $PID)"
echo ""
echo "📊 Monitoring output..."
sleep 8

# 查找最新日志
LOG_FILE=$(ls -t test_hard_mining_*.log | head -1)

if [ -f "$LOG_FILE" ]; then
    echo ""
    echo "======================================================================"
    echo "📋 Looking for Scores Debug output..."
    echo "======================================================================"
    
    # 等待并查找调试输出
    for i in {1..20}; do
        if grep -q "Scores Debug" "$LOG_FILE" 2>/dev/null; then
            echo ""
            echo "✅ Found Scores Debug!"
            grep -A 10 "Scores Debug" "$LOG_FILE" | head -20
            break
        elif grep -q "Scores收集" "$LOG_FILE" 2>/dev/null; then
            echo ""
            echo "✅ Found Scores收集!"
            grep -A 5 "Scores收集" "$LOG_FILE" | head -15
            break
        elif grep -q "Hard Sample Mining" "$LOG_FILE" 2>/dev/null; then
            echo ""
            echo "🎯 Found Hard Sample Mining!"
            grep -A 8 "Hard Sample Mining" "$LOG_FILE" | head -20
            break
        fi
        sleep 2
        if [ $((i % 5)) -eq 0 ]; then
            echo "   Waiting... ($i/20)"
        fi
    done
    
    echo ""
    echo "======================================================================"
    echo "📝 Full log: $LOG_FILE"
    echo "======================================================================"
else
    echo "❌ No log file found!"
fi


