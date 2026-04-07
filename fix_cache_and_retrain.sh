#!/bin/bash
# 删除cache并重新训练 - 使用真实轮廓数据

echo "================================================================================"
echo "🔥 删除cache，强制加载真实轮廓.ft文件"
echo "================================================================================"
echo

# 删除cache
echo "步骤1：删除cache文件..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/val/labels.cache

if [ $? -eq 0 ]; then
    echo "✅ cache已删除"
else
    echo "⚠️  cache删除失败或不存在"
fi

echo

# 验证.ft文件
echo "步骤2：验证.ft文件..."
ft_count=$(find datasets/labels -name "*.ft" | wc -l)
echo "找到 $ft_count 个.ft文件"

# 检查第一个.ft文件
first_ft=$(find datasets/labels -name "*.ft" | head -1)
if [ -f "$first_ft" ]; then
    echo "示例文件: $first_ft"
    line_count=$(wc -l < "$first_ft")
    first_line=$(head -1 "$first_ft")
    data_len=$(echo "$first_line" | wc -w)
    ft_coef=$(( ($data_len - 1 - 2) / 4 ))
    
    echo "  行数: $line_count"
    echo "  第一行数据长度: $data_len"
    echo "  推断ft_coef: $ft_coef"
fi

echo
echo "================================================================================"
echo "🚀 重新训练 - 使用真实轮廓数据"
echo "================================================================================"
echo

# 重新训练
cd /root/autodl-tmp/ultralytics-main
python train_yolov8n_fourier_SEPARATED.py

echo
echo "================================================================================"
echo "✅ 完成！"
echo "================================================================================"






