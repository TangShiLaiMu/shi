#!/bin/bash

echo "================================================================================"
echo "🌟 Fourier PSD 统计分析 - 快速启动"
echo "================================================================================"

# 检测数据集路径
echo ""
echo "🔍 检测数据集路径..."

DATASET_PATHS=(
    "/root/autodl-tmp/calibration_dataset/train"
    "../calibration_dataset/train"
    "calibration_dataset/train"
)

FOUND_PATH=""
for path in "${DATASET_PATHS[@]}"; do
    if [ -d "$path/labels" ]; then
        FOUND_PATH="$path"
        echo "✅ 找到数据集: $FOUND_PATH"
        break
    fi
done

if [ -z "$FOUND_PATH" ]; then
    echo "❌ 未找到数据集！"
    echo ""
    echo "请检查以下路径是否存在："
    for path in "${DATASET_PATHS[@]}"; do
        echo "  - $path/labels"
    done
    echo ""
    echo "当前工作目录: $(pwd)"
    echo ""
    read -p "请输入数据集路径（到train目录）: " USER_PATH
    if [ -d "$USER_PATH/labels" ]; then
        FOUND_PATH="$USER_PATH"
        echo "✅ 使用路径: $FOUND_PATH"
    else
        echo "❌ 路径无效: $USER_PATH/labels"
        exit 1
    fi
fi

# 检查.ft文件
FT_COUNT=$(find "$FOUND_PATH/labels" -name "*.ft" 2>/dev/null | wc -l)
TXT_COUNT=$(find "$FOUND_PATH/labels" -name "*.txt" 2>/dev/null | wc -l)

echo ""
echo "📊 数据集统计:"
echo "   - 标签文件(.txt): $TXT_COUNT"
echo "   - Fourier文件(.ft): $FT_COUNT"

if [ $FT_COUNT -eq 0 ]; then
    echo ""
    echo "❌ 未找到.ft文件！"
    echo ""
    echo "请确认："
    echo "1. 是否已生成Fourier系数文件（.ft）？"
    echo "2. .ft文件是否在 $FOUND_PATH/labels 目录？"
    echo ""
    echo "生成.ft文件的方法："
    echo "  - 使用YOLOv5-FT的fourier_gen.py生成"
    echo "  - 或者从segmentation masks生成"
    exit 1
fi

# 修改脚本中的路径（如果需要）
if [ "$FOUND_PATH" != "calibration_dataset/train" ]; then
    echo ""
    echo "🔧 临时设置路径..."
    export DATASET_PATH="$FOUND_PATH"
fi

# 运行脚本
echo ""
echo "================================================================================"
echo "🚀 开始分析..."
echo "================================================================================"
echo ""

if [ -n "$DATASET_PATH" ]; then
    # 使用环境变量传递路径
    python3 -c "
import sys
sys.path.insert(0, '.')
# 修改DATA_PATH
import compute_class_psd_statistics as script
script.DATA_PATH = '$DATASET_PATH'
script.main()
"
else
    python3 compute_class_psd_statistics.py
fi

# 检查输出
echo ""
echo "================================================================================"
echo "📊 检查输出文件..."
echo "================================================================================"

if [ -f "class_psd_statistics.pth" ]; then
    echo "✅ class_psd_statistics.pth - 已生成"
else
    echo "❌ class_psd_statistics.pth - 未生成"
fi

if [ -f "class_psd_analysis.png" ]; then
    echo "✅ class_psd_analysis.png - 已生成"
    echo ""
    echo "请查看可视化图片，确认类别频谱特征是否有差异！"
else
    echo "⚠️  class_psd_analysis.png - 未生成（可能是matplotlib未安装）"
fi

echo ""
echo "================================================================================"
echo "✅ 分析完成！"
echo "================================================================================"

