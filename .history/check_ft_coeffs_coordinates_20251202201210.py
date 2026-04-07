"""
快速检查ft_coeffs.npy的坐标范围
用于诊断Fourier XY Loss坐标系统是否匹配
"""

import numpy as np
import glob
from pathlib import Path

def check_ft_coeffs_coordinates():
    """检查ft_coeffs.npy的坐标系统"""
    
    print("="*80)
    print("🔍 检查Fourier Coefficients坐标系统")
    print("="*80)
    
    # 查找所有ft_coeffs文件
    patterns = [
        'datasets/*/ft_coeffs/*.npy',
        'datasets/*/train/ft_coeffs/*.npy',
        'datasets/*/valid/ft_coeffs/*.npy',
        '/root/autodl-tmp/calibration_dataset/train/ft_coeffs/*.npy',
        '/root/autodl-tmp/calibration_dataset/valid/ft_coeffs/*.npy',
    ]
    
    ft_files = []
    for pattern in patterns:
        ft_files.extend(glob.glob(pattern))
    
    if len(ft_files) == 0:
        print("❌ 未找到任何ft_coeffs.npy文件！")
        print("\n请检查以下路径：")
        for pattern in patterns:
            print(f"  - {pattern}")
        return
    
    print(f"\n✅ 找到 {len(ft_files)} 个ft_coeffs文件")
    print(f"   示例路径: {ft_files[0]}")
    
    # 检查前20个文件的坐标范围
    print("\n" + "="*80)
    print("📊 坐标范围统计（前20个文件）")
    print("="*80)
    
    all_xy_values = []
    all_coef_values = []
    
    for i, ft_file in enumerate(ft_files[:20]):
        try:
            ft_coeffs = np.load(ft_file)
            
            if ft_coeffs.ndim != 2:
                print(f"⚠️  文件 {Path(ft_file).name}: shape异常 {ft_coeffs.shape}")
                continue
            
            # 提取xy坐标（前2列）
            xy = ft_coeffs[:, :2]
            # 提取傅里叶系数（后面的列）
            coef = ft_coeffs[:, 2:] if ft_coeffs.shape[1] > 2 else None
            
            all_xy_values.append(xy)
            if coef is not None:
                all_coef_values.append(coef)
            
            # 打印前10个文件的详细信息
            if i < 10:
                print(f"\n文件 {i+1}: {Path(ft_file).name}")
                print(f"  Shape: {ft_coeffs.shape}")
                print(f"  目标数: {ft_coeffs.shape[0]}")
                print(f"  XY坐标范围: min={xy.min():.4f}, max={xy.max():.4f}, mean={xy.mean():.4f}")
                if coef is not None:
                    print(f"  Coef范围: min={coef.min():.4f}, max={coef.max():.4f}, mean={coef.mean():.4f}")
        
        except Exception as e:
            print(f"❌ 加载失败: {Path(ft_file).name}, 错误: {e}")
    
    # 统计所有样本的坐标范围
    if len(all_xy_values) > 0:
        all_xy = np.concatenate(all_xy_values, axis=0)
        
        print("\n" + "="*80)
        print("📊 整体统计（所有检查的文件）")
        print("="*80)
        print(f"总样本数: {all_xy.shape[0]}")
        print(f"\nXY坐标统计:")
        print(f"  全局min: {all_xy.min():.4f}")
        print(f"  全局max: {all_xy.max():.4f}")
        print(f"  全局mean: {all_xy.mean():.4f}")
        print(f"  全局std: {all_xy.std():.4f}")
        
        print(f"\n  X坐标: min={all_xy[:, 0].min():.4f}, max={all_xy[:, 0].max():.4f}")
        print(f"  Y坐标: min={all_xy[:, 1].min():.4f}, max={all_xy[:, 1].max():.4f}")
        
        # 诊断坐标系统
        print("\n" + "="*80)
        print("🎯 坐标系统诊断")
        print("="*80)
        
        max_abs = all_xy.abs().max()
        
        if max_abs > 100:
            print(f"❌ 绝对坐标（像素单位）：max_abs={max_abs:.2f} > 100")
            print("   → 需要转换为相对偏移（相对于anchor中心）")
            print("   → ft_xy_loss会计算错误！")
            print("\n🔧 建议修复：")
            print("   1. 临时：降低ft_xy_weight到0.001（从0.1）")
            print("   2. 根本：修复坐标转换逻辑")
        
        elif max_abs > 10:
            print(f"⚠️  归一化坐标（图像比例）：max_abs={max_abs:.2f} (10-100)")
            print("   → 可能是归一化到[0,1]的坐标")
            print("   → 仍然与网络输出（相对偏移[-1,1]）不匹配")
            print("\n🔧 建议修复：")
            print("   1. 临时：降低ft_xy_weight到0.01（从0.1）")
            print("   2. 根本：检查预处理脚本的坐标系统")
        
        elif max_abs > 2:
            print(f"⚠️  相对坐标但范围偏大：max_abs={max_abs:.2f} (2-10)")
            print("   → 可能坐标未正确归一化")
            print("\n🔧 建议：")
            print("   - 检查预处理脚本")
        
        else:
            print(f"✅ 相对偏移（正常范围）：max_abs={max_abs:.2f} < 2")
            print("   → 坐标系统匹配，xy_loss应该正常")
            print("   → 问题可能在其他地方（如simplified matching的随机性）")
        
        # 检查系数范围
        if len(all_coef_values) > 0:
            all_coef = np.concatenate(all_coef_values, axis=0)
            print(f"\n傅里叶系数统计:")
            print(f"  全局min: {all_coef.min():.4f}")
            print(f"  全局max: {all_coef.max():.4f}")
            print(f"  全局mean: {all_coef.mean():.4f}")
            print(f"  全局std: {all_coef.std():.4f}")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    check_ft_coeffs_coordinates()

