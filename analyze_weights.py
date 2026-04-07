#!/usr/bin/env python3
"""
分析results28和results29的权重配置
"""

# results28 epoch 1
r28_xy = 0.08116
r28_coef = 0.20008
r28_total = 0.89158

# results29 epoch 1  
r29_xy = 0.07138
r29_coef = 0.18697
r29_total = 1.9716

# results38 epoch 1 (差的)
r38_xy = 0.11866
r38_coef = 0.10718
r38_total = 0.30736

print("="*80)
print("反推傅里叶损失权重配置")
print("="*80)
print()

print("results28 (mAP50-95: 0.387):")
print(f"  原始损失: xy={r28_xy:.5f}, coef={r28_coef:.5f}, total={r28_total:.5f}")
print(f"  假设对称权重 w1=w2=w:")
print(f"    w ≈ {r28_total:.5f} / ({r28_xy:.5f} + {r28_coef:.5f}) = {r28_total / (r28_xy + r28_coef):.2f}")
print()

print("results29 (mAP50-95约0.38):")
print(f"  原始损失: xy={r29_xy:.5f}, coef={r29_coef:.5f}, total={r29_total:.5f}")
print(f"  假设对称权重 w1=w2=w:")
print(f"    w ≈ {r29_total:.5f} / ({r29_xy:.5f} + {r29_coef:.5f}) = {r29_total / (r29_xy + r29_coef):.2f}")
print()

print("results38 (mAP50-95: 0.308, 差):")
print(f"  原始损失: xy={r38_xy:.5f}, coef={r38_coef:.5f}, total={r38_total:.5f}")
print(f"  假设对称权重 w1=w2=w:")
print(f"    w ≈ {r38_total:.5f} / ({r38_xy:.5f} + {r38_coef:.5f}) = {r38_total / (r38_xy + r38_coef):.2f}")
print()

print("="*80)
print("结论:")
print("="*80)
print("results28/29 使用的权重约为 3-8")
print("results38 使用的权重约为 1.4（过小！）")
print()
print("当前 Filter.py 配置: ft_xy_weight=1.0, ft_coef_weight=0.04")
print("这与 results38 的情况接近（总权重过小）")
print()
print("推荐修正为（假设YOLOv5-FT风格，coef权重更大）:")
print("  ft_xy_weight = 1.0")
print("  ft_coef_weight = 10.0  # 或更高")
print("  这样 ft_total ≈ 1.0*0.07 + 10.0*0.19 ≈ 1.97 (接近results29)")
print("="*80)
