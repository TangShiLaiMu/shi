#!/bin/bash
# 自动化脚本：替换官方loss.py和tal.py，并修复双检测头支持

set -e  # 遇到错误立即退出

echo "================================================================================"
echo "🔧 自动修复：替换官方loss.py和tal.py"
echo "================================================================================"

# 步骤1: 下载官方v8.2.88（如果不存在）
if [ ! -d "/root/autodl-tmp/ultralytics-official" ]; then
    echo ""
    echo "📥 步骤1: 下载官方ultralytics v8.2.88..."
    cd /root/autodl-tmp
    git clone https://github.com/ultralytics/ultralytics.git ultralytics-official
    cd ultralytics-official
    git checkout v8.2.88
    echo "✅ 官方代码下载完成"
else
    echo ""
    echo "✅ 官方代码已存在，跳过下载"
fi

# 步骤2: 替换loss.py和tal.py
echo ""
echo "📝 步骤2: 替换loss.py和tal.py..."
cd /root/autodl-tmp/ultralytics-main

# 备份
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.modified_backup
cp ultralytics/utils/tal.py ultralytics/utils/tal.py.modified_backup
echo "✅ 已备份修改后的文件"

# 替换
cp /root/autodl-tmp/ultralytics-official/ultralytics/utils/loss.py ultralytics/utils/loss.py
cp /root/autodl-tmp/ultralytics-official/ultralytics/utils/tal.py ultralytics/utils/tal.py
echo "✅ 已替换为官方v8.2.88版本"

# 步骤3: 修复tasks.py
echo ""
echo "🔧 步骤3: 修复tasks.py中的双检测头处理..."
python3 fix_after_replacement.py

# 步骤4: 清理cache
echo ""
echo "🗑️  步骤4: 清理旧cache..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ Cache已清理"

# 步骤5: 验证修复
echo ""
echo "================================================================================"
echo "📊 修复完成！"
echo "================================================================================"
echo ""
echo "✅ 已替换为官方loss.py和tal.py"
echo "✅ 已修复tasks.py支持双检测头"
echo "✅ 已清理cache"
echo ""
echo "EdgeAware自定义模块保留："
ls -1 ultralytics/nn/modules/network/ | head -5
ls -1 ultralytics/nn/modules/fourier_fitting.py 2>/dev/null && echo "  ✅ fourier_fitting.py" || echo "  ⚠️  fourier_fitting.py缺失"
ls -1 ultralytics/nn/modules/network/Filter.py 2>/dev/null && echo "  ✅ Filter.py (FTInfer)" || echo "  ⚠️  Filter.py缺失"
echo ""
echo "下一步："
echo "  1. 测试YOLOv8n: python train_yolov8n_pure.py"
echo "  2. 训练EdgeAware: python train_edgeaware.py"
echo "================================================================================"


# 自动化脚本：替换官方loss.py和tal.py，并修复双检测头支持

set -e  # 遇到错误立即退出

echo "================================================================================"
echo "🔧 自动修复：替换官方loss.py和tal.py"
echo "================================================================================"

# 步骤1: 下载官方v8.2.88（如果不存在）
if [ ! -d "/root/autodl-tmp/ultralytics-official" ]; then
    echo ""
    echo "📥 步骤1: 下载官方ultralytics v8.2.88..."
    cd /root/autodl-tmp
    git clone https://github.com/ultralytics/ultralytics.git ultralytics-official
    cd ultralytics-official
    git checkout v8.2.88
    echo "✅ 官方代码下载完成"
else
    echo ""
    echo "✅ 官方代码已存在，跳过下载"
fi

# 步骤2: 替换loss.py和tal.py
echo ""
echo "📝 步骤2: 替换loss.py和tal.py..."
cd /root/autodl-tmp/ultralytics-main

# 备份
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.modified_backup
cp ultralytics/utils/tal.py ultralytics/utils/tal.py.modified_backup
echo "✅ 已备份修改后的文件"

# 替换
cp /root/autodl-tmp/ultralytics-official/ultralytics/utils/loss.py ultralytics/utils/loss.py
cp /root/autodl-tmp/ultralytics-official/ultralytics/utils/tal.py ultralytics/utils/tal.py
echo "✅ 已替换为官方v8.2.88版本"

# 步骤3: 修复tasks.py
echo ""
echo "🔧 步骤3: 修复tasks.py中的双检测头处理..."
python3 fix_after_replacement.py

# 步骤4: 清理cache
echo ""
echo "🗑️  步骤4: 清理旧cache..."
rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache
rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache
echo "✅ Cache已清理"

# 步骤5: 验证修复
echo ""
echo "================================================================================"
echo "📊 修复完成！"
echo "================================================================================"
echo ""
echo "✅ 已替换为官方loss.py和tal.py"
echo "✅ 已修复tasks.py支持双检测头"
echo "✅ 已清理cache"
echo ""
echo "EdgeAware自定义模块保留："
ls -1 ultralytics/nn/modules/network/ | head -5
ls -1 ultralytics/nn/modules/fourier_fitting.py 2>/dev/null && echo "  ✅ fourier_fitting.py" || echo "  ⚠️  fourier_fitting.py缺失"
ls -1 ultralytics/nn/modules/network/Filter.py 2>/dev/null && echo "  ✅ Filter.py (FTInfer)" || echo "  ⚠️  Filter.py缺失"
echo ""
echo "下一步："
echo "  1. 测试YOLOv8n: python train_yolov8n_pure.py"
echo "  2. 训练EdgeAware: python train_edgeaware.py"
echo "================================================================================"

