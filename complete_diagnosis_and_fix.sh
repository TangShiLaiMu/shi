#!/bin/bash
################################################################################
# 完整诊断与修复脚本
################################################################################

echo "================================================================================"
echo "🔍 完整诊断与修复流程"
echo "================================================================================"

# 1. 快速检查当前参数
echo -e "\n1️⃣  快速参数检查..."
python quick_check.py
CHECK_RESULT=$?

if [ $CHECK_RESULT -ne 0 ]; then
    echo -e "\n⚠️  参数未生效，开始修复..."
    
    # 2. 卸载旧包
    echo -e "\n2️⃣  卸载旧的 ultralytics 包..."
    pip uninstall ultralytics -y
    
    # 3. 清理 Python 缓存
    echo -e "\n3️⃣  清理 Python 缓存..."
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find . -type f -name "*.pyc" -delete 2>/dev/null || true
    
    # 4. 重新安装本地包
    echo -e "\n4️⃣  安装本地 ultralytics 包..."
    pip install -e .
    
    # 5. 再次验证
    echo -e "\n5️⃣  验证修复结果..."
    python quick_check.py
    if [ $? -ne 0 ]; then
        echo -e "\n❌ 修复失败！请检查错误信息"
        exit 1
    fi
fi

# 6. 检查数据集
echo -e "\n6️⃣  检查数据集..."
python check_all_labels.py | tail -20

# 7. 清理旧训练结果
echo -e "\n7️⃣  清理旧训练结果..."
rm -rf runs/detect/edgeaware_fixed
echo "   ✅ 已删除旧结果"

# 8. 提示开始训练
echo -e "\n================================================================================"
echo "✅ 诊断与修复完成！"
echo "================================================================================"
echo -e "\n现在可以开始训练了："
echo "   python train_edgeaware_fixed.py"
echo -e "\n预期结果（Epoch 1）："
echo "   cls_loss: < 10 (之前是 986)"
echo "   Recall:   > 5% (之前是 0.2%)"
echo "================================================================================"





