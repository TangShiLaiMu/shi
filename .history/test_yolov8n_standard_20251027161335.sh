#!/bin/bash
# 用标准YOLOv8n测试数据集，验证bbox标签是否正常

echo "================================================================================"
echo "🔍 用标准YOLOv8n测试数据集 - 验证bbox标签是否正常"
echo "================================================================================"
echo ""
echo "这将测试标准YOLOv8n（不使用EdgeAware，不使用FT）："
echo "  - 如果cls_loss<10 → bbox标签正常，EdgeAware模型有问题"
echo "  - 如果cls_loss>10000 → bbox标签本身有问题，需要修复"
echo ""
echo "================================================================================"

yolo detect train \
  data=datasets/safe.yaml \
  model=yolov8n.pt \
  batch=4 \
  epochs=2 \
  imgsz=640 \
  device=0 \
  workers=0

