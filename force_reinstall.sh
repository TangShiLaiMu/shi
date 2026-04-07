#!/bin/bash
set -e

echo "================================================================================"
echo "🚨 强制重新安装 ultralytics（确保修复生效）"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

# 1. 停止所有训练进程
echo ""
echo "1️⃣  停止所有训练进程..."
pkill -f "python.*train" || true
sleep 3

# 2. 完全卸载
echo ""
echo "2️⃣  完全卸载旧版本..."
pip uninstall ultralytics -y 2>/dev/null || true
pip uninstall ultralytics -y 2>/dev/null || true  # 执行两次确保干净

# 3. 清理所有缓存
echo ""
echo "3️⃣  清理所有缓存..."
python -m pip cache purge
rm -rf ~/.cache/pip
rm -rf build/ dist/ *.egg-info
find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
find . -type f -name "*.pyc" -delete 2>/dev/null || true

# 4. 验证关键修复是否存在
echo ""
echo "4️⃣  验证本地代码修复..."

# 检查 tal.py
TAL_CIOU=$(grep -n "CIoU=True" ultralytics/utils/tal.py | head -1)
TAL_EPS=$(grep -n "gt_(eps)" ultralytics/utils/tal.py | head -1)

if [ -z "$TAL_CIOU" ]; then
    echo "   ❌ tal.py: 缺少 CIoU=True"
    exit 1
fi

if [ -z "$TAL_EPS" ]; then
    echo "   ❌ tal.py: 缺少 gt_(eps)"
    exit 1
fi

echo "   ✅ tal.py: CIoU=True (line: ${TAL_CIOU%%:*})"
echo "   ✅ tal.py: gt_(eps) (line: ${TAL_EPS%%:*})"

# 检查 loss.py
LOSS_TOPK=$(grep -n "def __init__(self, model, tal_topk=10" ultralytics/utils/loss.py | head -1)
LOSS_SPLIT=$(grep -n "pred_distri, pred_scores = .*split" ultralytics/utils/loss.py | head -1)
LOSS_SPLIT_ORDER=$(grep -n "(self.reg_max \* 4, self.nc), 1" ultralytics/utils/loss.py | head -1)
LOSS_CIOU=$(grep -n "CIoU=True" ultralytics/utils/loss.py | head -1)

if [ -z "$LOSS_TOPK" ]; then
    echo "   ❌ loss.py: 默认topk不是10"
    exit 1
fi

if [ -z "$LOSS_SPLIT" ]; then
    echo "   ❌ loss.py: 找不到 pred_distri, pred_scores split"
    exit 1
fi

if [ -z "$LOSS_SPLIT_ORDER" ]; then
    echo "   ❌ loss.py: split顺序错误！应该是 (self.reg_max * 4, self.nc)"
    echo "   当前代码可能是 (self.nc, self.reg_max * 4) ← 这会导致cls_loss爆炸！"
    exit 1
fi

if [ -z "$LOSS_CIOU" ]; then
    echo "   ❌ loss.py: 缺少 CIoU=True"
    exit 1
fi

echo "   ✅ loss.py: tal_topk=10 (line: ${LOSS_TOPK%%:*})"
echo "   ✅ loss.py: split顺序正确 (line: ${LOSS_SPLIT%%:*})"
echo "   ✅ loss.py: CIoU=True (line: ${LOSS_CIOU%%:*})"

# 5. 重新安装（强制）
echo ""
echo "5️⃣  重新安装本地代码..."
pip install -e . --no-cache-dir --force-reinstall

# 6. 验证安装
echo ""
echo "6️⃣  验证安装结果..."

python << 'PYEOF'
import sys
import os

# 验证导入路径
import ultralytics
print(f"   - ultralytics 路径: {ultralytics.__file__}")

# 验证 TaskAlignedAssigner 参数
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.models.yolo.detect import DetectionTrainer

# 创建一个临时检测器来验证参数
import torch
from ultralytics import YOLO

print("\n   验证 TaskAlignedAssigner 参数...")
model = YOLO('yolov8n.yaml')
model.model.to('cpu')

# 获取 loss 函数
from ultralytics.utils.loss import v8DetectionLoss
loss_fn = v8DetectionLoss(model.model)

print(f"   ✅ topk = {loss_fn.assigner.topk}")
print(f"   ✅ alpha = {loss_fn.assigner.alpha}")
print(f"   ✅ beta = {loss_fn.assigner.beta}")

assert loss_fn.assigner.topk == 10, f"topk应该是10，实际是{loss_fn.assigner.topk}"
assert loss_fn.assigner.beta == 6.0, f"beta应该是6.0，实际是{loss_fn.assigner.beta}"

print("\n   ✅ 所有参数正确！")
PYEOF

if [ $? -eq 0 ]; then
    echo ""
    echo "================================================================================"
    echo "✅ 安装成功！参数已验证！"
    echo "================================================================================"
    echo ""
    echo "现在可以重新训练："
    echo "  python train_edgeaware_batch8.py"
    echo ""
else
    echo ""
    echo "================================================================================"
    echo "❌ 验证失败！请检查错误信息"
    echo "================================================================================"
    exit 1
fi

