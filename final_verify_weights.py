#!/usr/bin/env python3
"""
最终验证：results29权重配置
"""
import sys
sys.path.insert(0, r'c:\Users\Administrator\Desktop\ultralytics-main')

from ultralytics import YOLO

print("="*80)
print("🔍 最终验证：results29权重配置")
print("="*80)
print()

# 加载模型
print("📦 加载模型...")
model = YOLO('ultralytics/cfg/models/v8/yolov8n-Fourier-Separated.yaml')
print()

# 检查FTInfer头
print("📊 检查FTInfer头:")
ftinfer_found = False
for i, m in enumerate(model.model.model):
    if m.__class__.__name__ == 'FTInfer':
        print(f"   ✅ 找到FTInfer头 (层{i}): {m.__class__.__name__}")
        
        if hasattr(m, 'ft_xy_weight'):
            print(f"      ft_xy_weight = {m.ft_xy_weight}")
            if m.ft_xy_weight == 25.0:
                print("      ✅ 正确！(results29)")
            else:
                print(f"      ❌ 错误！应该是25.0")
        else:
            print("      ❌ 没有ft_xy_weight属性")
        
        if hasattr(m, 'ft_coef_weight'):
            print(f"      ft_coef_weight = {m.ft_coef_weight}")
            if m.ft_coef_weight == 1.0:
                print("      ✅ 正确！(results29)")
            else:
                print(f"      ❌ 错误！应该是1.0")
        else:
            print("      ❌ 没有ft_coef_weight属性")
        
        ftinfer_found = True
        break

if not ftinfer_found:
    print("   ❌ 未找到FTInfer头！")

print()

# 检查Loss函数配置
print("📊 检查Loss函数配置:")
if hasattr(model.model, 'loss'):
    print(f"   Loss类型: {type(model.model.loss).__name__}")
    
    if hasattr(model.model.loss, 'ft_xy_weight'):
        ft_xy = model.model.loss.ft_xy_weight
        print(f"   ft_xy_weight = {ft_xy}")
        if ft_xy == 25.0:
            print("   ✅ 正确！(results29)")
        else:
            print(f"   ❌ 错误！应该是25.0，当前是{ft_xy}")
    else:
        print("   ❌ 未找到ft_xy_weight")
    
    if hasattr(model.model.loss, 'ft_coef_weight'):
        ft_coef = model.model.loss.ft_coef_weight
        print(f"   ft_coef_weight = {ft_coef}")
        if ft_coef == 1.0:
            print("   ✅ 正确！(results29)")
        else:
            print(f"   ❌ 错误！应该是1.0，当前是{ft_coef}")
    else:
        print("   ❌ 未找到ft_coef_weight")
else:
    print("   ❌ 模型没有loss属性")

print()
print("="*80)
print("📋 预期Fourier占比计算：")
print()
print("   假设:")
print("   - 检测loss (box+cls+dfl) ≈ 10.0")
print("   - ft_xy_loss ≈ 0.025 (未加权)")
print("   - ft_coef_loss ≈ 0.005 (未加权)")
print()
print("   Results29计算:")
print("   - Fourier weighted = 0.025×25.0 + 0.005×1.0 = 0.630")
print("   - 占比 = 0.630 / 10.0 = 6.3% ❌ 不对！")
print()
print("   实际results29（第1个epoch）:")
print("   - train_ft_total_loss ≈ 2.5")
print("   - Detection total ≈ 13.6")
print("   - 占比 = 2.5 / 13.6 = 18.4% ✅")
print()
print("   如果看到:")
print("   - ft_xy_weight=12.0, ft_coef_weight=0.4 → 占比约9% ❌")
print("   - ft_xy_weight=25.0, ft_coef_weight=1.0 → 占比约18% ✅")
print("="*80)
