#!/bin/bash
# 替换loss.py和tal.py为官方版本

set -e

echo "=================================================="
echo "🔄 替换loss.py和tal.py为官方版本"
echo "=================================================="

WORK_DIR="/root/autodl-tmp/ultralytics-main"
OFFICIAL_DIR="/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88"

# 检查目录
if [ ! -d "$OFFICIAL_DIR" ]; then
    echo "❌ 官方版本目录不存在: $OFFICIAL_DIR"
    exit 1
fi

cd "$WORK_DIR"

# 备份并替换 loss.py
echo ""
echo "📦 处理 loss.py..."
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/loss.py" ultralytics/utils/loss.py
echo "✅ loss.py 替换完成"

# 备份并替换 tal.py
echo ""
echo "📦 处理 tal.py..."
cp ultralytics/utils/tal.py ultralytics/utils/tal.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/tal.py" ultralytics/utils/tal.py
echo "✅ tal.py 替换完成"

# 清理缓存
echo ""
echo "🧹 清理缓存文件..."
rm -f datasets/*.cache
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ 缓存清理完成"

echo ""
echo "=================================================="
echo "✅ 替换完成！"
echo "=================================================="
echo ""
echo "⚠️  下一步："
echo "1. 检查 tasks.py 的双检测头修复是否还在"
echo "2. 运行训练测试: python train_yolov8n_pure_fixed.py"
echo ""

# 替换loss.py和tal.py为官方版本

set -e

echo "=================================================="
echo "🔄 替换loss.py和tal.py为官方版本"
echo "=================================================="

WORK_DIR="/root/autodl-tmp/ultralytics-main"
OFFICIAL_DIR="/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88"

# 检查目录
if [ ! -d "$OFFICIAL_DIR" ]; then
    echo "❌ 官方版本目录不存在: $OFFICIAL_DIR"
    exit 1
fi

cd "$WORK_DIR"

# 备份并替换 loss.py
echo ""
echo "📦 处理 loss.py..."
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/loss.py" ultralytics/utils/loss.py
echo "✅ loss.py 替换完成"

# 备份并替换 tal.py
echo ""
echo "📦 处理 tal.py..."
cp ultralytics/utils/tal.py ultralytics/utils/tal.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/tal.py" ultralytics/utils/tal.py
echo "✅ tal.py 替换完成"

# 清理缓存
echo ""
echo "🧹 清理缓存文件..."
rm -f datasets/*.cache
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ 缓存清理完成"

echo ""
echo "=================================================="
echo "✅ 替换完成！"
echo "=================================================="
echo ""
echo "⚠️  下一步："
echo "1. 检查 tasks.py 的双检测头修复是否还在"
echo "2. 运行训练测试: python train_yolov8n_pure_fixed.py"
echo ""

# 替换loss.py和tal.py为官方版本

set -e

echo "=================================================="
echo "🔄 替换loss.py和tal.py为官方版本"
echo "=================================================="

WORK_DIR="/root/autodl-tmp/ultralytics-main"
OFFICIAL_DIR="/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88"

# 检查目录
if [ ! -d "$OFFICIAL_DIR" ]; then
    echo "❌ 官方版本目录不存在: $OFFICIAL_DIR"
    exit 1
fi

cd "$WORK_DIR"

# 备份并替换 loss.py
echo ""
echo "📦 处理 loss.py..."
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/loss.py" ultralytics/utils/loss.py
echo "✅ loss.py 替换完成"

# 备份并替换 tal.py
echo ""
echo "📦 处理 tal.py..."
cp ultralytics/utils/tal.py ultralytics/utils/tal.py.backup
cp "$OFFICIAL_DIR/ultralytics/utils/tal.py" ultralytics/utils/tal.py
echo "✅ tal.py 替换完成"

# 清理缓存
echo ""
echo "🧹 清理缓存文件..."
rm -f datasets/*.cache
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ 缓存清理完成"

echo ""
echo "=================================================="
echo "✅ 替换完成！"
echo "=================================================="
echo ""
echo "⚠️  下一步："
echo "1. 检查 tasks.py 的双检测头修复是否还在"
echo "2. 运行训练测试: python train_yolov8n_pure_fixed.py"
echo ""

