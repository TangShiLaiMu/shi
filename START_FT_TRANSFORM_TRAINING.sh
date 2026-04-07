#!/bin/bash

# ============================================================================
# YOLOv8n-Fourier训练启动脚本 - FT系数变换版本
# ============================================================================
#
# 🎯 本次实验目标:
#    实现并测试数据增强中的ft_coeffs仿射变换功能
#
# 🔧 核心修复:
#    1. 在RandomPerspective类中添加apply_ft_coeffs方法
#    2. 使用仿射变换矩阵M正确变换傅里叶系数
#    3. 重新启用数据增强
#
# 📋 配置:
#    - 数据增强: 完全启用（保守参数）
#    - 傅里叶损失权重: ft_xy=2.5, ft_coef=0.1
#    - 期望傅里叶损失占比: 0.3-0.5%
#
# ============================================================================

echo "================================================================================"
echo "🚀 开始训练: YOLOv8n-Fourier (FT系数变换版本)"
echo "================================================================================"
echo ""
echo "📝 实验说明:"
echo "   - 已实现数据增强中的ft_coeffs仿射变换"
echo "   - 参考YOLOv5-FT的实现方法"
echo "   - 启用数据增强以提高泛化能力"
echo ""
echo "🎯 期望效果:"
echo "   - 训练/验证损失差距减小（减少过拟合）"
echo "   - mAP50稳定提升到0.70+"
echo "   - 指标不再大幅波动"
echo ""

# 激活环境
echo "🔧 准备环境..."
if [ -d "/root/miniconda3" ]; then
    source /root/miniconda3/etc/profile.d/conda.sh
    conda activate ultralytics
    echo "   ✅ Conda环境已激活"
else
    echo "   ℹ️ 未找到Conda，使用系统Python"
fi

# 显示环境信息
echo ""
echo "📦 环境信息:"
python -c "import torch; print(f'   Python: {torch.__version__}')" 2>/dev/null || echo "   Python: 系统版本"
python -c "import torch; print(f'   PyTorch: {torch.__version__}')" 2>/dev/null || echo "   ⚠️ PyTorch未安装"
python -c "import torch; print(f'   CUDA: {torch.cuda.is_available()}')" 2>/dev/null || echo "   ⚠️ 无法检测CUDA"
python -c "import torch; print(f'   GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')" 2>/dev/null || echo "   GPU: N/A"

# 创建输出目录
OUTPUT_DIR="runs/train/yolov8n_fourier_ft_transform"
mkdir -p "$OUTPUT_DIR"

echo ""
echo "================================================================================"
echo "▶️  开始训练..."
echo "================================================================================"
echo ""

# 运行训练并保存输出
python train_yolov8n_fourier_FT_TRANSFORM.py 2>&1 | tee training_ft_transform_output.txt

# 检查训练结果
if [ $? -eq 0 ]; then
    echo ""
    echo "================================================================================"
    echo "✅ 训练成功完成!"
    echo "================================================================================"
    echo ""
    echo "📁 结果保存位置:"
    echo "   - 模型权重: $OUTPUT_DIR/weights/"
    echo "   - 训练日志: training_ft_transform_output.txt"
    echo "   - CSV结果: $OUTPUT_DIR/results.csv"
    echo ""
    echo "🔍 快速查看结果:"
    if [ -f "$OUTPUT_DIR/results.csv" ]; then
        echo "   最后5个epoch的mAP50:"
        tail -n 5 "$OUTPUT_DIR/results.csv" | cut -d',' -f1,10
        echo ""
    fi
    
    echo "💡 下一步:"
    echo "   1. 分析 training_ft_transform_output.txt 中的傅里叶损失占比"
    echo "   2. 检查 results.csv 中的mAP50曲线是否稳定上升"
    echo "   3. 对比之前无数据增强的results21.csv和results22.csv"
    echo "   4. 如果效果好，考虑进一步增加数据增强强度"
    echo ""
else
    echo ""
    echo "================================================================================"
    echo "❌ 训练失败"
    echo "================================================================================"
    echo ""
    echo "📋 请检查 training_ft_transform_output.txt 获取错误详情"
    echo ""
    exit 1
fi





