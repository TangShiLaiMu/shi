#!/usr/bin/env python3
"""
直接检查cache文件中的ft_coef
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

import pickle
from pathlib import Path

print("="*80)
print("🔍 检查cache文件中的ft_coef")
print("="*80)
print()

# 查找cache文件
cache_locations = [
    '/root/autodl-tmp/calibration_dataset/train/labels.cache',
    'datasets/calibration_dataset/train/labels.cache',
    '/root/autodl-tmp/ultralytics-main/datasets/calibration_dataset/train/labels.cache',
]

cache_found = None
for cache_path in cache_locations:
    p = Path(cache_path)
    if p.exists():
        cache_found = p
        print(f"✅ 找到cache: {cache_path}")
        break

if cache_found is None:
    print("⚠️  未找到cache文件")
    print("   搜索路径:")
    for p in cache_locations:
        print(f"     - {p}")
    print()
    print("这意味着cache还未生成，训练时会自动创建")
    print("="*80)
    sys.exit(0)

print()

# 读取cache
try:
    with open(cache_found, 'rb') as f:
        cache = pickle.load(f)
    
    print(f"Cache信息:")
    print(f"  版本: {cache.get('version', 'unknown')}")
    print(f"  hash: {cache.get('hash', 'unknown')[:16]}...")
    
    if 'labels' in cache:
        print(f"  labels数量: {len(cache['labels'])}")
        
        # 检查第一个label
        if len(cache['labels']) > 0:
            first_label = cache['labels'][0]
            print()
            print(f"第一个label包含的字段:")
            for key in first_label.keys():
                val = first_label[key]
                if hasattr(val, 'shape'):
                    print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
                else:
                    print(f"  {key}: type={type(val)}")
            
            print()
            
            # 检查ft_coeffs
            if 'ft_coeffs' in first_label:
                ft_coeffs = first_label['ft_coeffs']
                print(f"ft_coeffs详细信息:")
                print(f"  shape: {ft_coeffs.shape}")
                print(f"  dtype: {ft_coeffs.dtype}")
                
                if len(ft_coeffs.shape) > 1:
                    ft_len = ft_coeffs.shape[1]
                    ft_coef_from_cache = (ft_len - 2) // 4
                    
                    print(f"  ft_length: {ft_len}")
                    print(f"  推断ft_coef: {ft_coef_from_cache}")
                    print()
                    
                    # 显示几个样本
                    print(f"  前3个目标的ft_coeffs:")
                    for i in range(min(3, ft_coeffs.shape[0])):
                        print(f"    [{i}] ft_len={ft_coeffs[i].shape[0] if len(ft_coeffs[i].shape) > 0 else 0}")
                    
                    print()
                    print("="*80)
                    print("🎯 结论")
                    print("="*80)
                    print()
                    print(f"  cache中存储的ft_coef: {ft_coef_from_cache}")
                    print(f"  data.yaml中的ft_coef: 4 (从配置)")
                    print()
                    
                    if ft_coef_from_cache != 4:
                        print(f"  🚨 不匹配！cache={ft_coef_from_cache}, yaml=4")
                        print()
                        print("  解决方案:")
                        print(f"  1. 删除cache: rm '{cache_found}'")
                        print("  2. 重新训练，系统会重新生成cache（ft_coef=4）")
                    else:
                        print("  ✅ 匹配！cache与yaml一致")
            else:
                print("  ⚠️ cache中没有ft_coeffs字段")
    else:
        print("  ⚠️ cache中没有labels字段")

except Exception as e:
    print(f"❌ 读取cache失败: {e}")
    import traceback
    traceback.print_exc()

print()
print("="*80)

