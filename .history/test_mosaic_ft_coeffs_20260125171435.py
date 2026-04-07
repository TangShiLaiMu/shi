#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试Mosaic ft_coeffs拼接逻辑
"""

import numpy as np

# 模拟4张图片的情况
mosaic_labels = [
    {"cls": np.array([0, 1, 2]), "ft_coeffs": np.random.rand(3, 18)},  # 3个实例，有ft_coeffs
    {"cls": np.array([0, 1]), "ft_coeffs": np.random.rand(2, 18)},     # 2个实例，有ft_coeffs
    {"cls": np.array([0, 1, 2, 3]), "ft_coeffs": None},                # 4个实例，无ft_coeffs
    {"cls": np.array([]), "ft_coeffs": None},                          # 0个实例
]

print("=" * 80)
print("模拟Mosaic拼接")
print("=" * 80)

# 拼接cls
cls_list = []
for labels in mosaic_labels:
    cls_list.append(labels["cls"])
    print(f"cls长度: {len(labels['cls'])}, ft_coeffs: {labels['ft_coeffs'] is not None}")

cls_concat = np.concatenate([c for c in cls_list if len(c) > 0], 0)
print(f"\n拼接后cls总数: {len(cls_concat)}")

# 模拟good掩码（假设clip后过滤掉了2个实例）
good = np.array([True, True, False, True, True, True, True, False, True])  # 9个实例 -> 7个保留
print(f"good掩码长度: {len(good)}")
print(f"good掩码中True的数量: {np.sum(good)}")

# 当前的拼接逻辑
ft_coeffs_list = []
ft_dim = 18

for labels in mosaic_labels:
    n_instances = len(labels["cls"])
    
    if n_instances == 0:
        continue
    
    if labels["ft_coeffs"] is not None and len(labels["ft_coeffs"]) > 0:
        if len(labels["ft_coeffs"]) == n_instances:
            ft_coeffs_list.append(labels["ft_coeffs"])
        elif len(labels["ft_coeffs"]) < n_instances:
            padding = np.zeros((n_instances - len(labels["ft_coeffs"]), ft_dim), dtype=np.float32)
            ft_coeffs_list.append(np.concatenate([labels["ft_coeffs"], padding], 0))
        else:
            ft_coeffs_list.append(labels["ft_coeffs"][:n_instances])
    else:
        ft_coeffs_list.append(np.zeros((n_instances, ft_dim), dtype=np.float32))

ft_coeffs_concat = np.concatenate(ft_coeffs_list, 0)
print(f"\nft_coeffs_concat长度: {len(ft_coeffs_concat)}")

# 检查维度匹配
if len(ft_coeffs_concat) == len(good):
    ft_coeffs_final = ft_coeffs_concat[good]
    print(f"✅ 维度匹配！过滤后ft_coeffs长度: {len(ft_coeffs_final)}")
else:
    print(f"❌ 维度不匹配: {len(ft_coeffs_concat)} vs {len(good)}")
    print(f"   差异: {len(ft_coeffs_concat) - len(good)}")

