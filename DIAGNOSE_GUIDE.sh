#!/bin/bash

echo "="
echo "🔍 诊断和修复向导"
echo "="
echo ""

echo "📍 当前问题: ft_coeffs数值爆炸 → loss爆炸 → nan"
echo ""

echo "🔎 第1步: 检查归一化日志"
echo "----------------------------------------"
echo "运行以下命令查看最近的训练日志:"
echo ""
echo "  tail -n 100 outpu.txt | grep '归一化'"
echo ""
echo "✅ 正常输出应该是:"
echo "   ✅ [归一化执行] ft_coeffs范围: [0.02, 638.77] → 归一化中..."
echo "   ✅ [归一化完成] 结果范围: [0.0001, 0.9981], 非零: 180/180"
echo "                            ^^^^^^^^^^^^^^^^"
echo "                            应该在 [0, 1] 范围!"
echo ""
echo "❌ 异常输出 (旧日志):"
echo "   ✅ [归一化执行] ft_coeffs范围: [-16628416.00, 367036992.00]"
echo "   ✅ [归一化完成] 结果范围: [-25981.9004, 573495.3125]"
echo "                            ^^^^^^^^^^^^^^^^^^^^^"
echo "                            千万级别! 错误!"
echo ""
read -p "按回车继续..."

echo ""
echo "🔎 第2步: 检查损失权重"
echo "----------------------------------------"
echo "当前Filter.py中的权重:"
grep -E "self\.ft_xy_weight|self\.ft_coef_weight" ultralytics/nn/modules/network/Filter.py | head -2
echo ""
echo "✅ 应该是:"
echo "   self.ft_xy_weight = 2.5"
echo "   self.ft_coef_weight = 0.1"
echo ""
echo "❌ 如果看到 10.0 或 0.4，说明代码未更新!"
echo ""
read -p "按回车继续..."

echo ""
echo "🔎 第3步: 检查Mosaic代码"
echo "----------------------------------------"
if grep -q "ft_coeffs保持归一化状态" ultralytics/data/augment.py; then
    echo "✅ Mosaic._update_labels: 已修复 (不再变换ft_coeffs)"
else
    echo "❌ Mosaic._update_labels: 未修复!"
    echo "   应该看到注释: '✅ ft_coeffs保持归一化状态[0,1]，不做任何变换！'"
fi
echo ""
read -p "按回车继续..."

echo ""
echo "🔎 第4步: 检查apply_ft_coeffs"
echo "----------------------------------------"
if grep -q "Step 0: 反归一化" ultralytics/data/augment.py; then
    echo "✅ apply_ft_coeffs: 已修复 (添加了反归一化逻辑)"
else
    echo "❌ apply_ft_coeffs: 未修复!"
    echo "   应该看到注释: '🔧 Step 0: 反归一化 [0,1] → 像素坐标'"
fi
echo ""
read -p "按回车继续..."

echo ""
echo "="
echo "🔧 修复行动"
echo "="
echo ""

echo "如果以上任何检查失败，执行:"
echo ""
echo "  bash EMERGENCY_RESTART.sh"
echo ""
echo "这将:"
echo "  1. 停止所有训练进程"
echo "  2. 清除Python缓存"
echo "  3. 验证代码修改"
echo "  4. 重新加载模块"
echo ""
echo "然后启动新训练:"
echo ""
echo "  python train_yolov8n_fourier_NORMALIZED.py"
echo ""
echo "观察前10个batch的输出，应该看到:"
echo "  - ft_coeffs范围: [0.0001, 0.9999]"
echo "  - ft_xy_loss: < 10"
echo "  - ft_xy_weight: 2.5"
echo ""



