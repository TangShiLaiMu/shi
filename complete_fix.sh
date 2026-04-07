#!/bin/bash

echo "================================================================================"
echo "🔧 完整修复流程"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

echo ""
echo "步骤1: 停止当前训练"
echo "================================================================================"
pkill -f "train" 2>/dev/null
sleep 2
echo "✓ 已停止"

echo ""
echo "步骤2: 卸载pip版本的ultralytics"
echo "================================================================================"
pip uninstall ultralytics -y
echo "✓ 已卸载"

echo ""
echo "步骤3: 清除Python缓存"
echo "================================================================================"
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete 2>/dev/null
find . -name "*.pyo" -delete 2>/dev/null
echo "✓ 缓存已清除"

echo ""
echo "步骤4: 以可编辑模式安装本地ultralytics"
echo "================================================================================"
pip install -e .
echo "✓ 已安装"

echo ""
echo "步骤5: 验证修复"
echo "================================================================================"
python -c "
import ultralytics
print('ultralytics路径:', ultralytics.__file__)
print()

from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss

model = YOLO('yolov8n.yaml')
loss_fn = v8DetectionLoss(model.model)

print('TaskAlignedAssigner参数:')
print('  topk:', loss_fn.assigner.topk)
print('  beta:', loss_fn.assigner.beta)
print('  alpha:', loss_fn.assigner.alpha)
print()

if loss_fn.assigner.topk == 20 and loss_fn.assigner.beta == 2.5:
    print('✅ 参数正确！topk=20, beta=2.5')
    print()
    print('下一步: 重新开始训练')
    print('  python train_edgeaware_batch8.py')
elif loss_fn.assigner.topk == 13 and loss_fn.assigner.beta == 4.0:
    print('🔴 警告：参数仍是旧值 topk=13, beta=4.0')
    print('  可能需要重启Python环境或服务器')
else:
    print(f'❓ 未知参数组合: topk={loss_fn.assigner.topk}, beta={loss_fn.assigner.beta}')
"

echo ""
echo "================================================================================"
echo "✅ 修复完成！"
echo "================================================================================"





