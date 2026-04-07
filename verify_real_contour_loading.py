#!/usr/bin/env python3
"""
验证是否使用了真实轮廓数据
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from pathlib import Path
import pickle

print("="*80)
print("🔍 验证真实轮廓数据加载")
print("="*80)
print()

# 步骤1：检查.ft文件
print("步骤1：检查.ft文件...")
ft_files = list(Path('datasets/labels').glob('*.ft'))
print(f"  找到 {len(ft_files)} 个.ft文件")

if len(ft_files) > 0:
    # 检查第一个文件
    with open(ft_files[0]) as f:
        line = f.readline().strip()
        parts = line.split()
    
    print(f"  示例文件: {ft_files[0].name}")
    print(f"  数据长度: {len(parts)} (class + {len(parts)-1}维系数)")
    print(f"  推断ft_coef: {(len(parts)-1-2)//4}")
    print()
    
    if len(parts) == 19:  # 1 + 18
        print("  ✅ .ft文件有18维系数（ft_coef=4）")
        print("  ✅ 这是真实轮廓数据！")
    elif len(parts) == 15:  # 1 + 14
        print("  ⚠️  .ft文件有14维系数（ft_coef=3）")
        print("  ⚠️  可能是从旧bbox生成的")
    else:
        print(f"  ⚠️  未知维度: {len(parts)}")

print()

# 步骤2：检查cache
print("步骤2：检查cache...")
cache_paths = [
    Path('/root/autodl-tmp/calibration_dataset/train/labels.cache'),
    Path('/root/autodl-tmp/calibration_dataset/valid/labels.cache'),
]

cache_found = False
for cache_path in cache_paths:
    if cache_path.exists():
        print(f"  ⚠️  发现cache: {cache_path}")
        cache_found = True
        
        # 读取cache检查ft_coeffs
        try:
            with open(cache_path, 'rb') as f:
                cache = pickle.load(f)
            
            if 'labels' in cache and len(cache['labels']) > 0:
                first_label = cache['labels'][0]
                if 'ft_coeffs' in first_label:
                    ft_shape = first_label['ft_coeffs'].shape
                    if len(ft_shape) > 1:
                        cached_ft_len = ft_shape[1]
                        print(f"      cache中的ft_len: {cached_ft_len}")
                        print(f"      推断ft_coef: {(cached_ft_len-2)//4}")
                        
                        if cached_ft_len == 18:
                            print(f"      ✅ cache使用真实轮廓数据（18维）")
                        elif cached_ft_len == 14:
                            print(f"      ❌ cache使用矩形数据（14维）")
                            print(f"      → 需要删除cache重新加载！")
                        else:
                            print(f"      ⚠️  未知维度: {cached_ft_len}")
        except Exception as e:
            print(f"      ❌ 读取cache失败: {e}")

if not cache_found:
    print("  ✅ 没有cache文件")
    print("  → 训练时会从.ft文件加载真实轮廓数据")

print()

# 步骤3：建议
print("="*80)
print("🎯 建议")
print("="*80)
print()

if cache_found:
    print("⚠️  发现cache文件，可能影响真实数据加载")
    print()
    print("立即删除cache:")
    for cache_path in cache_paths:
        if cache_path.exists():
            print(f"  rm {cache_path}")
    print()
    print("然后重新训练:")
    print("  python train_yolov8n_fourier_SEPARATED.py")
else:
    print("✅ 没有cache，可以直接训练")
    print()
    print("  python train_yolov8n_fourier_SEPARATED.py")
    print()
    print("训练时会：")
    print("  1. 从.ft文件加载真实轮廓数据（18维）")
    print("  2. 使用丰富的形状信息")
    print("  3. 预期性能提升到0.75-0.80+")

print()
print("="*80)

