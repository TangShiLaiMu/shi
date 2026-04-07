#!/bin/bash

echo "========================================="
echo "🔧 修复 BaseModel._predict_once 并测试"
echo "========================================="

# 1. 强制重新安装
echo ""
echo "1️⃣ 强制重新安装 ultralytics..."
pip uninstall -y ultralytics
pip install -e . --no-cache-dir

# 2. 验证修复
echo ""
echo "2️⃣ 验证修复..."
python3 -c "
import torch
from ultralytics import YOLO

print('=' * 80)
print('🔍 测试双头模型输出')
print('=' * 80)

# 加载模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

# 训练模式测试
model.model.train()
x = torch.randn(1, 3, 640, 640)

with torch.no_grad():
    output = model.model._predict_once(x)

print(f'\n训练模式输出:')
print(f'  类型: {type(output)}')
if isinstance(output, list):
    print(f'  ✅ list, 长度={len(output)}')
    if len(output) == 6:
        print(f'  ✅ 双头输出正确: 6个tensor')
    else:
        print(f'  ❌ 长度错误: {len(output)} (预期6)')
else:
    print(f'  ❌ 类型错误: {type(output)}')

# eval模式测试
print(f'\neval模式输出:')
model.model.eval()
with torch.no_grad():
    output = model.model._predict_once(x)

print(f'  类型: {type(output)}')
if isinstance(output, list):
    print(f'  ✅ list, 长度={len(output)}')
elif isinstance(output, tuple):
    print(f'  ⚠️  tuple (推理模式), 长度={len(output)}')
    if len(output) >= 2:
        print(f'     第2个元素类型: {type(output[1])}')
else:
    print(f'  类型: {type(output)}')

print('=' * 80)
"

echo ""
echo "========================================="
echo "✅ 修复完成！如果上面显示'✅ 双头输出正确: 6个tensor'，"
echo "   则可以运行: python3 train_edgeaware_dual_fixed.py"
echo "========================================="



