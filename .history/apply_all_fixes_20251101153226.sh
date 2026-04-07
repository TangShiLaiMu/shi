#!/bin/bash
# 一键应用所有修复到远程服务器
# 使用方法：bash apply_all_fixes.sh

echo "================================"
echo "🔧 应用所有EdgeAware修复"
echo "================================"

# 1. 检查Python环境
echo ""
echo "【步骤1】检查Python环境..."
python3 --version || { echo "❌ Python3未安装！"; exit 1; }

# 2. 安装缺失依赖
echo ""
echo "【步骤2】安装缺失依赖..."
pip install psutil pyyaml pandas seaborn -q || echo "⚠️  部分依赖安装失败，继续..."

# 3. 验证修复已应用
echo ""
echo "【步骤3】验证关键修复..."

# 检查loss.py是否已修复
if grep -q "tal_topk=20" ultralytics/utils/loss.py; then
    echo "  ✓ loss.py: tal_topk已改为20"
else
    echo "  ❌ loss.py: tal_topk仍为10，需要手动修改！"
fi

if grep -q "alpha=0.3" ultralytics/utils/loss.py; then
    echo "  ✓ loss.py: alpha已改为0.3"
else
    echo "  ❌ loss.py: alpha仍为0.5，需要手动修改！"
fi

# 检查dataset.py的concatenate修复
if grep -q 'lb\["cls"\].reshape(-1, 1)' ultralytics/data/dataset.py; then
    echo "  ✓ dataset.py: np.concatenate维度已修复"
else
    echo "  ⚠️  dataset.py: 可能未修复concatenate bug"
fi

# 检查safe.yaml路径配置
if grep -q "train: train_json.txt" datasets/safe.yaml; then
    echo "  ✓ safe.yaml: 使用相对路径"
else
    echo "  ⚠️  safe.yaml: 可能使用绝对路径"
fi

# 4. 运行深度诊断
echo ""
echo "【步骤4】运行深度诊断（检查数据标签和anchor匹配）..."
echo "说明：此脚本会检查GT bbox与anchor points的匹配情况"
echo "按Ctrl+C跳过诊断，直接训练"
sleep 2

python3 deep_diagnose_assignment.py 2>&1 | tee diagnosis_output.txt || {
    echo "⚠️  诊断脚本执行失败，继续训练..."
}

# 5. 检查模型输出
echo ""
echo "【步骤5】检查模型forward输出..."
python3 check_model_forward.py 2>&1 | tee model_check_output.txt || {
    echo "⚠️  模型检查失败，继续训练..."
}

# 6. 提示用户
echo ""
echo "================================"
echo "📊 诊断完成！"
echo "================================"
echo ""
echo "诊断结果已保存到："
echo "  - diagnosis_output.txt"
echo "  - model_check_output.txt"
echo ""
echo "请检查输出中是否有以下关键警告："
echo "  ❌ '没有anchor points在bbox内'"
echo "  ❌ '数值过小/过大'"
echo "  ❌ '包含NaN/Inf'"
echo ""
read -p "是否继续训练？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "训练已取消"
    exit 0
fi

# 7. 开始训练
echo ""
echo "================================"
echo "🚀 开始训练EdgeAware模型"
echo "================================"
python3 train_fixed.py

echo ""
echo "================================"
echo "✅ 训练脚本已执行"
echo "================================"


# 一键应用所有修复到远程服务器
# 使用方法：bash apply_all_fixes.sh

echo "================================"
echo "🔧 应用所有EdgeAware修复"
echo "================================"

# 1. 检查Python环境
echo ""
echo "【步骤1】检查Python环境..."
python3 --version || { echo "❌ Python3未安装！"; exit 1; }

# 2. 安装缺失依赖
echo ""
echo "【步骤2】安装缺失依赖..."
pip install psutil pyyaml pandas seaborn -q || echo "⚠️  部分依赖安装失败，继续..."

# 3. 验证修复已应用
echo ""
echo "【步骤3】验证关键修复..."

# 检查loss.py是否已修复
if grep -q "tal_topk=20" ultralytics/utils/loss.py; then
    echo "  ✓ loss.py: tal_topk已改为20"
else
    echo "  ❌ loss.py: tal_topk仍为10，需要手动修改！"
fi

if grep -q "alpha=0.3" ultralytics/utils/loss.py; then
    echo "  ✓ loss.py: alpha已改为0.3"
else
    echo "  ❌ loss.py: alpha仍为0.5，需要手动修改！"
fi

# 检查dataset.py的concatenate修复
if grep -q 'lb\["cls"\].reshape(-1, 1)' ultralytics/data/dataset.py; then
    echo "  ✓ dataset.py: np.concatenate维度已修复"
else
    echo "  ⚠️  dataset.py: 可能未修复concatenate bug"
fi

# 检查safe.yaml路径配置
if grep -q "train: train_json.txt" datasets/safe.yaml; then
    echo "  ✓ safe.yaml: 使用相对路径"
else
    echo "  ⚠️  safe.yaml: 可能使用绝对路径"
fi

# 4. 运行深度诊断
echo ""
echo "【步骤4】运行深度诊断（检查数据标签和anchor匹配）..."
echo "说明：此脚本会检查GT bbox与anchor points的匹配情况"
echo "按Ctrl+C跳过诊断，直接训练"
sleep 2

python3 deep_diagnose_assignment.py 2>&1 | tee diagnosis_output.txt || {
    echo "⚠️  诊断脚本执行失败，继续训练..."
}

# 5. 检查模型输出
echo ""
echo "【步骤5】检查模型forward输出..."
python3 check_model_forward.py 2>&1 | tee model_check_output.txt || {
    echo "⚠️  模型检查失败，继续训练..."
}

# 6. 提示用户
echo ""
echo "================================"
echo "📊 诊断完成！"
echo "================================"
echo ""
echo "诊断结果已保存到："
echo "  - diagnosis_output.txt"
echo "  - model_check_output.txt"
echo ""
echo "请检查输出中是否有以下关键警告："
echo "  ❌ '没有anchor points在bbox内'"
echo "  ❌ '数值过小/过大'"
echo "  ❌ '包含NaN/Inf'"
echo ""
read -p "是否继续训练？(y/n) " -n 1 -r
echo
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "训练已取消"
    exit 0
fi

# 7. 开始训练
echo ""
echo "================================"
echo "🚀 开始训练EdgeAware模型"
echo "================================"
python3 train_fixed.py

echo ""
echo "================================"
echo "✅ 训练脚本已执行"
echo "================================"

