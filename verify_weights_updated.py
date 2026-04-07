#!/usr/bin/env python3
"""
快速验证Filter.py中的权重是否已更新
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

print("="*80)
print("🔍 验证傅里叶损失权重")
print("="*80)
print()

# 方法1: 检查源代码
print("📄 检查 Filter.py 源代码:")
with open('/root/autodl-tmp/ultralytics-main/ultralytics/nn/modules/network/Filter.py', 'r') as f:
    lines = f.readlines()
    for i, line in enumerate(lines):
        if 'ft_xy_weight' in line or 'ft_coef_weight' in line:
            print(f"  Line {i+1}: {line.rstrip()}")
print()

# 方法2: 导入模块检查
print("🐍 导入模块检查:")
try:
    from ultralytics import YOLO
    model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')
    
    # 找到FTInfer头
    for name, module in model.model.named_modules():
        if 'FTInfer' in module.__class__.__name__:
            print(f"  找到FTInfer模块: {name}")
            if hasattr(module, 'ft_xy_weight'):
                print(f"    ✅ ft_xy_weight = {module.ft_xy_weight}")
            if hasattr(module, 'ft_coef_weight'):
                print(f"    ✅ ft_coef_weight = {module.ft_coef_weight}")
            break
except Exception as e:
    print(f"  ❌ 导入失败: {e}")

print()
print("="*80)
print("预期值:")
print("  ✅ ft_xy_weight = 10.0")
print("  ✅ ft_coef_weight = 0.4")
print()
print("如果看到的是0.1和0.004，说明权重未更新！")
print("="*80)





