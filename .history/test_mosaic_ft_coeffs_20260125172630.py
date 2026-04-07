#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试Mosaic ft_coeffs拼接逻辑 - 边界情况
"""

import numpy as np

# 模拟4张图片的情况（包括空图片）
mosaic_labels = [
    {"cls": np.array([0, 1, 2]), "ft_coeffs": np.random.rand(3, 18)},  # 3个实例，有ft_coeffs
    {"cls": np.array([0, 1]), "ft_coeffs": np.random.rand(2, 18)},     # 2个实例，有ft_coeffs
    {"cls": np.array([0, 1, 2, 3]), "ft_coeffs": None},                # 4个实例，无ft_coeffs
    {"cls": np.array([]), "ft_coeffs": None},                          # ⚠️ 0个实例（空图片）
]

print("=" * 80)
print("模拟Mosaic拼接（包含空图片）")
print("=" * 80)

# 调试信息
debug_info = []
for idx, labels in enumerate(mosaic_labels):
    n_cls = len(labels["cls"])
    n_ft = len(labels.get("ft_coeffs", [])) if labels.get("ft_coeffs") is not None else 0
    debug_info.append(f"img{idx}: cls={n_cls}, ft={n_ft}")
    print(f"img{idx}: cls长度={n_cls}, ft_coeffs={labels['ft_coeffs'] is not None}")

# 拼接cls（只包含非空的）
cls_list = []
for labels in mosaic_labels:
    if len(labels["cls"]) > 0:
        cls_list.append(labels["cls"])

cls_concat = np.concatenate(cls_list, 0)
print(f"\n拼接后cls总数: {len(cls_concat)}")

# 模拟good掩码（假设clip后过滤掉了2个实例）
good = np.array([True, True, False, True, True, True, True, False, True])  # 9个实例 -> 7个保留
print(f"good掩码长度: {len(good)}")
print(f"good掩码中True的数量: {np.sum(good)}")

# 当前的拼接逻辑（修复后）
ft_coeffs_list = []
ft_dim = 18

for idx, labels in enumerate(mosaic_labels):
    n_instances = len(labels["cls"])
    
    # ⚠️ 关键：跳过空图片
    if n_instances == 0:
        print(f"  → img{idx}: 跳过（空图片）")
        continue
    
    if labels["ft_coeffs"] is not None and len(labels["ft_coeffs"]) > 0:
        if len(labels["ft_coeffs"]) == n_instances:
            ft_coeffs_list.append(labels["ft_coeffs"])
            print(f"  → img{idx}: ft_coeffs数量匹配 ({n_instances})")
        elif len(labels["ft_coeffs"]) < n_instances:
            padding = np.zeros((n_instances - len(labels["ft_coeffs"]), ft_dim), dtype=np.float32)
            ft_coeffs_list.append(np.concatenate([labels["ft_coeffs"], padding], 0))
            print(f"  → img{idx}: ft_coeffs补零 ({len(labels['ft_coeffs'])} → {n_instances})")
        else:
            ft_coeffs_list.append(labels["ft_coeffs"][:n_instances])
            print(f"  → img{idx}: ft_coeffs截断 ({len(labels['ft_coeffs'])} → {n_instances})")
    else:
        ft_coeffs_list.append(np.zeros((n_instances, ft_dim), dtype=np.float32))
        print(f"  → img{idx}: ft_coeffs创建零填充 ({n_instances})")

ft_coeffs_concat = np.concatenate(ft_coeffs_list, 0)
print(f"\nft_coeffs_concat长度: {len(ft_coeffs_concat)}")

# 计算total_instances_before_filter（修复后的逻辑）
total_instances_before_filter = sum(
    len(labels["cls"]) for labels in mosaic_labels 
    if "cls" in labels and len(labels["cls"]) > 0  # ⚠️ 跳过空图片
)
print(f"total_instances_before_filter: {total_instances_before_filter}")

# 检查维度匹配
if len(ft_coeffs_concat) == len(good):
    ft_coeffs_final = ft_coeffs_concat[good]
    print(f"\n✅ 维度匹配！过滤后ft_coeffs长度: {len(ft_coeffs_final)}")
else:
    print(f"\n❌ 维度不匹配:")
    print(f"   ft_coeffs_concat: {len(ft_coeffs_concat)}")
    print(f"   good掩码: {len(good)}")
    print(f"   差异: {len(ft_coeffs_concat) - len(good)}")

print("\n" + "=" * 80)
print("测试总结")
print("=" * 80)
print(f"初始状态: {', '.join(debug_info)}")
print(f"拼接策略: 跳过空图片 (n_instances == 0)")
print(f"结果: {'✅ 成功' if len(ft_coeffs_concat) == len(good) else '❌ 失败'}")
