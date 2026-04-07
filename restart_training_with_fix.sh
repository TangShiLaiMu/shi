#!/bin/bash
# 完整重启训练流程：停止 → 修复 → 诊断 → 重启

set -e

echo "=============================================================="
echo "🔧 完整重启训练流程"
echo "=============================================================="

# 1. 停止当前训练
echo ""
echo "Step 1: 停止当前训练..."
pkill -f "python.*train" || true
sleep 5
echo "✅ 训练已停止"

# 2. 更新 tasks.py
echo ""
echo "Step 2: 更新 tasks.py（处理推理模式tuple）..."
python3 quick_update_tasks.py

# 3. 重新安装
echo ""
echo "Step 3: 强制重新安装..."
pip uninstall ultralytics -y > /dev/null 2>&1 || true
rm -rf build/ dist/ *.egg-info ultralytics.egg-info
pip install -e . > /dev/null 2>&1
echo "✅ 重新安装完成"

# 4. 运行诊断
echo ""
echo "Step 4: 运行诊断..."
echo "=============================================================="
python3 diagnose_model_output.py

# 5. 询问是否继续
echo ""
echo "=============================================================="
read -p "诊断完成！是否开始训练？(y/n) " -n 1 -r
echo ""

if [[ $REPLY =~ ^[Yy]$ ]]
then
    echo ""
    echo "Step 5: 开始训练..."
    echo "=============================================================="
    python3 train_edgeaware_dual_fixed.py
else
    echo "❌ 训练已取消"
    exit 0
fi



