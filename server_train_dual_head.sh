#!/bin/bash
# 服务器端：双头模型完整训练流程
# 执行：bash server_train_dual_head.sh

set -e  # 遇到错误立即退出

echo "=============================================================="
echo "🚀 YOLOv8-EdgeAware 双头模型训练流程"
echo "=============================================================="

# 1. 停止旧训练
echo ""
echo "Step 1: 停止旧训练进程..."
pkill -f "python.*train" || true
sleep 3
echo "✅ 旧训练已停止"

# 2. 切换到项目目录
cd /root/autodl-tmp/ultralytics-main
echo ""
echo "Step 2: 当前目录: $(pwd)"

# 3. 快速修复缩进错误
echo ""
echo "Step 3: 修复 tasks.py 缩进错误..."
echo "=============================================================="
python3 quick_fix_indent.py
echo ""

# 4. 强制重新安装
echo ""
echo "Step 4: 强制重新安装ultralytics..."
echo "=============================================================="
bash force_reinstall.sh

# 5. 验证修复
echo ""
echo "Step 5: 验证关键修复..."
echo "=============================================================="

# 验证loss.py split顺序
echo "🔍 验证 loss.py split顺序..."
python3 - <<'EOF'
import re
with open('ultralytics/utils/loss.py', 'r') as f:
    content = f.read()
    match = re.search(r'(pred_\w+),\s*(pred_\w+)\s*=.*split\(\(([\d\s,*\w.]+)\)', content)
    if match:
        var1, var2, sizes = match.groups()
        print(f"  {var1}, {var2} = ...split(({sizes}))")
        if 'pred_distri' in var1 and 'reg_max' in sizes.split(',')[0]:
            print("  ✅ split顺序正确：pred_distri在前")
        else:
            print("  ❌ split顺序错误！")
            exit(1)
    else:
        print("  ❌ 未找到split语句！")
        exit(1)
EOF

# 验证tasks.py 收集检测头输出
echo ""
echo "🔍 验证 tasks.py 收集检测头输出..."
python3 - <<'EOF'
with open('ultralytics/nn/tasks.py', 'r') as f:
    content = f.read()
    if 'detection_outputs = []' in content:
        print("  ✅ 已添加detection_outputs收集逻辑")
    else:
        print("  ❌ 未找到detection_outputs！")
        exit(1)
    
    if "m.__class__.__name__ in ('Detect', 'FTInfer')" in content:
        print("  ✅ 已添加检测头判断逻辑")
    else:
        print("  ❌ 未找到检测头判断！")
        exit(1)
    
    if 'detection_outputs.extend(x)' in content:
        print("  ✅ 已使用extend展开输出")
    else:
        print("  ❌ 未使用extend！")
        exit(1)
EOF

# 验证模型配置
echo ""
echo "🔍 验证 yolov8-EdgeAware.yaml 双头配置..."
python3 - <<'EOF'
import yaml
with open('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', 'r') as f:
    cfg = yaml.safe_load(f)
    
    # 统计检测头
    detect_count = 0
    ftinfer_count = 0
    
    for layer in cfg.get('head', []):
        if isinstance(layer, list) and len(layer) >= 3:
            layer_type = layer[2]
            if layer_type == 'Detect':
                detect_count += 1
            elif layer_type == 'FTInfer':
                ftinfer_count += 1
    
    print(f"  Detect头数量: {detect_count}")
    print(f"  FTInfer头数量: {ftinfer_count}")
    
    if detect_count >= 1 and ftinfer_count >= 1:
        print("  ✅ 双头模型配置正确")
    else:
        print("  ❌ 模型配置错误：不是双头模型！")
        exit(1)
    
    print(f"  ft_coef: {cfg.get('ft_coef', 'N/A')}")
    print(f"  nc: {cfg.get('nc', 'N/A')}")
EOF

echo ""
echo "=============================================================="
echo "✅ 所有验证通过！"
echo "=============================================================="

# 6. 开始训练
echo ""
echo "Step 6: 开始双头模型训练..."
echo "=============================================================="
echo "模型: yolov8-EdgeAware.yaml (Detect + FTInfer)"
echo "损失: ImprovedFourierDetectionLoss"
echo "Batch: 8 (避免OOM)"
echo "Epochs: 200"
echo "=============================================================="
echo ""

# 运行训练脚本
python3 train_edgeaware_dual_fixed.py

echo ""
echo "=============================================================="
echo "🎉 训练完成！"
echo "=============================================================="

