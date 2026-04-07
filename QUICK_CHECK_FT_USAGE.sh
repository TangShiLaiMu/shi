#!/bin/bash
# 🔍 快速检查.ft文件是否被使用

echo "================================================================================"
echo "🔍 快速检查.ft文件是否被使用"
echo "================================================================================"
echo ""

cd /root/autodl-tmp/ultralytics-main

echo "📋 步骤1：检查.ft文件内容（前3个文件）"
echo ""

cd /root/autodl-tmp/calibration_dataset/train
ft_files=(*.ft)
for i in {0..2}; do
    if [ -f "${ft_files[$i]}" ]; then
        echo "📄 文件: ${ft_files[$i]}"
        echo "   内容（第一行）:"
        head -n 1 "${ft_files[$i]}"
        echo ""
    fi
done

cd /root/autodl-tmp/ultralytics-main

echo ""
echo "📋 步骤2：运行Python验证脚本"
echo ""

python verify_ft_file_usage.py

echo ""
echo "================================================================================"
echo "✅ 检查完成"
echo "================================================================================"





