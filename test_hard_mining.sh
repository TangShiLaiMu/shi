#!/bin/bash
################################################################################
# 🧪 快速测试 Hard Sample Mining
# 只训练1个epoch，检查调试输出是否出现
################################################################################

set -e

echo "======================================================================"
echo "🧪 测试 Hard Sample Mining (1 epoch)"
echo "======================================================================"
echo ""

# 1. 停止现有训练
echo "1️⃣ 停止现有训练进程..."
pkill -f "python.*train.*fourier" || echo "   ✅ 没有运行的训练进程"
sleep 2

# 2. 清理旧日志
echo ""
echo "2️⃣ 清理旧的测试日志..."
rm -f test_hard_mining_*.log
echo "   ✅ 日志已清理"

# 3. 临时修改训练脚本为1 epoch
echo ""
echo "3️⃣ 创建测试训练脚本..."
cat > train_test_hard_mining.py << 'EOF'
#!/usr/bin/env python3
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🧪 测试 Hard Sample Mining (1 epoch)")
print("="*80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')

# 训练（只1个epoch）
results = model.train(
    data='datasets/safe.yaml',
    epochs=1,  # 🔧 只测试1个epoch
    batch=8,
    imgsz=640,
    device=0,
    name='test_hard_mining',
    project='runs/detect',
    exist_ok=True,
    
    # 傅里叶参数
    ft_coef=4,
    n_loop=8,
    
    # 标准参数
    lr0=0.01,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    box=7.5,
    cls=0.5,
    dfl=1.5,
    mosaic=0.0,
    val=False,  # 🔧 跳过验证加速
)

print("\n" + "="*80)
print("✅ 测试完成!")
print("="*80)
EOF

chmod +x train_test_hard_mining.py
echo "   ✅ 测试脚本已创建"

# 4. 启动测试
echo ""
echo "4️⃣ 启动测试训练..."
LOG_FILE="test_hard_mining_$(date +%Y%m%d_%H%M%S).log"
echo "   📝 日志文件: $LOG_FILE"
echo ""

python train_test_hard_mining.py 2>&1 | tee "$LOG_FILE" &
TRAIN_PID=$!

echo "   🚀 训练已启动 (PID: $TRAIN_PID)"
echo ""
echo "======================================================================"
echo "📊 监控 Hard Mining 输出"
echo "======================================================================"
echo ""
echo "等待训练开始处理batch..."
echo ""

# 5. 实时监控关键输出
sleep 10  # 等待初始化

echo "🔍 查找 Hard Mining 调试输出..."
for i in {1..30}; do
    sleep 2
    
    # 检查是否有Hard Mining输出
    if grep -q "Hard Mining Debug" "$LOG_FILE" 2>/dev/null; then
        echo ""
        echo "✅ 找到 Hard Mining Debug 输出！"
        echo ""
        grep -A 10 "Hard Mining Debug" "$LOG_FILE" | head -20
        break
    elif grep -q "Hard Sample Mining" "$LOG_FILE" 2>/dev/null; then
        echo ""
        echo "✅ 找到 Hard Sample Mining 输出！"
        echo ""
        grep -A 5 "Hard Sample Mining" "$LOG_FILE" | head -20
        break
    elif grep -q "Fourier Loss Call Debug" "$LOG_FILE" 2>/dev/null; then
        echo ""
        echo "✅ 找到 Fourier Loss Call Debug 输出！"
        echo ""
        grep -A 8 "Fourier Loss Call Debug" "$LOG_FILE" | head -20
        break
    fi
    
    # 显示进度
    if [ $((i % 5)) -eq 0 ]; then
        echo "   等待中... ($i/30秒)"
    fi
done

echo ""
echo "======================================================================"
echo "📋 查看完整日志："
echo "   tail -f $LOG_FILE"
echo "======================================================================"
echo ""
echo "🛑 停止测试："
echo "   pkill -f train_test_hard_mining"
echo "======================================================================"

