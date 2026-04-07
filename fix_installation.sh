#!/bin/bash

echo "================================================================================"
echo "🔧 修复：确保使用本地修改的ultralytics"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

echo ""
echo "步骤1: 检查当前使用的ultralytics路径"
echo "================================================================================"
python -c "import ultralytics; print('当前ultralytics路径:', ultralytics.__file__)"

echo ""
echo "步骤2: 卸载pip安装的ultralytics"
echo "================================================================================"
pip uninstall ultralytics -y

echo ""
echo "步骤3: 清除Python缓存"
echo "================================================================================"
find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null
find . -name "*.pyc" -delete
find . -name "*.pyo" -delete
echo "✓ 缓存已清除"

echo ""
echo "步骤4: 以可编辑模式安装本地ultralytics"
echo "================================================================================"
pip install -e .

echo ""
echo "步骤5: 验证安装"
echo "================================================================================"
python -c "import ultralytics; print('新ultralytics路径:', ultralytics.__file__)"
python -c "from ultralytics.utils.loss import v8DetectionLoss; from ultralytics import YOLO; m = YOLO('yolov8n.yaml'); loss = v8DetectionLoss(m.model); print('TaskAlignedAssigner参数:'); print('  topk:', loss.assigner.topk); print('  beta:', loss.assigner.beta)"

echo ""
echo "================================================================================"
echo "✅ 修复完成！"
echo "================================================================================"
echo ""
echo "如果topk=20, beta=2.5 → 修复成功，可以开始训练"
echo "如果topk=13, beta=4.0 → 需要手动检查问题"





