#!/bin/bash

echo "================================================================================"
echo "🔍 EdgeAware 详细诊断训练启动脚本"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

echo ""
echo "步骤1: 测试模块导入..."
echo "================================================================================"
python test_import.py

if [ $? -ne 0 ]; then
    echo ""
    echo "❌ 模块导入失败！请先解决导入问题"
    exit 1
fi

echo ""
echo "步骤2: 启动详细诊断训练..."
echo "================================================================================"
echo "诊断内容："
echo "  - 每50个batch输出训练诊断"
echo "  - 每100个forward输出GSCNN诊断"
echo "  - 每个epoch输出验证诊断"
echo "  - 监控梯度、激活值、BatchNorm统计量"
echo ""
echo "开始训练..."
echo ""

python train_edgeaware_debug.py

