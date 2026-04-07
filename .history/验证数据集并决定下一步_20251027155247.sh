#!/bin/bash
# 验证数据集并决定下一步行动

echo "================================================================================"
echo "🔍 Step 1: 用标准YOLOv8n验证数据集bbox标签是否正常"
echo "================================================================================"
echo ""
echo "这将训练2个epoch来验证数据集："
echo "  - 如果cls_loss<10, box_loss>0 → bbox标签正常，问题在于FT标签缺失"
echo "  - 如果cls_loss>10000 → bbox标签本身有问题"
echo ""
echo "命令:"
echo "yolo detect train \\"
echo "  data=datasets/safe.yaml \\"
echo "  model=yolov8n.pt \\"
echo "  batch=4 \\"
echo "  epochs=2 \\"
echo "  imgsz=640 \\"
echo "  device=0"
echo ""
echo "================================================================================"
echo "按 Enter 继续，或 Ctrl+C 取消..."
read

yolo detect train \
  data=datasets/safe.yaml \
  model=yolov8n.pt \
  batch=4 \
  epochs=2 \
  imgsz=640 \
  device=0

echo ""
echo "================================================================================"
echo "📊 观察训练输出中的损失值："
echo "================================================================================"
echo ""
echo "如果看到："
echo "  Epoch  GPU_mem  box_loss  cls_loss  dfl_loss  Instances  Size"
echo "    1/2     2.5G     3.456     2.345     1.234        12    640  ← 正常"
echo ""
echo "✅ bbox标签正常 → 继续修改YOLOv8数据加载器支持FT标签"
echo ""
echo "如果看到："
echo "    1/2     9.6G         0    169200         0        11    640  ← 异常"
echo ""
echo "❌ bbox标签有问题 → 需要先修复bbox标签"
echo ""
echo "================================================================================"

