"""
测试ft_coeffs生成过程，验证坐标范围
"""

import numpy as np
import sys
sys.path.insert(0, '.')

from ultralytics.data.ft_utils import compute_coefficients

def test_ft_generation():
    """测试傅里叶系数生成"""
    
    print("="*80)
    print("🧪 测试Fourier Coefficients生成")
    print("="*80)
    
    # 测试几个不同大小的bbox
    test_cases = [
        {"name": "小目标", "xc": 0.3, "yc": 0.4, "w": 0.1, "h": 0.1},
        {"name": "中目标", "xc": 0.5, "yc": 0.5, "w": 0.3, "h": 0.3},
        {"name": "大目标", "xc": 0.7, "yc": 0.6, "w": 0.5, "h": 0.4},
        {"name": "边缘目标", "xc": 0.95, "yc": 0.95, "w": 0.1, "h": 0.1},
    ]
    
    all_xy = []
    
    for case in test_cases:
        xc, yc, w, h = case["xc"], case["yc"], case["w"], case["h"]
        
        # 生成矩形四个顶点（与ft_utils.py Line 117-122一致）
        ft_p = [
            xc - w / 2, yc - h / 2,  # 左上
            xc + w / 2, yc - h / 2,  # 右上
            xc + w / 2, yc + h / 2,  # 右下
            xc - w / 2, yc + h / 2,  # 左下
        ]
        
        # 计算傅里叶系数
        ft_coeffs = compute_coefficients(ft_p, terms=4, interp=True)
        
        # 提取前2项（a0, c0 = 中心点坐标）
        a0, c0 = ft_coeffs[0], ft_coeffs[1]
        all_xy.append([a0, c0])
        
        print(f"\n{case['name']}:")
        print(f"  输入bbox: xc={xc:.3f}, yc={yc:.3f}, w={w:.3f}, h={h:.3f}")
        print(f"  输出a0,c0: a0={a0:.6f}, c0={c0:.6f}")
        print(f"  全部系数（前6项）: {ft_coeffs[:6]}")
    
    # 统计
    all_xy = np.array(all_xy)
    
    print("\n" + "="*80)
    print("📊 坐标范围统计")
    print("="*80)
    print(f"XY (a0, c0) 范围:")
    print(f"  min = {all_xy.min():.6f}")
    print(f"  max = {all_xy.max():.6f}")
    print(f"  mean = {all_xy.mean():.6f}")
    
    print(f"\n  a0范围: [{all_xy[:, 0].min():.6f}, {all_xy[:, 0].max():.6f}]")
    print(f"  c0范围: [{all_xy[:, 1].min():.6f}, {all_xy[:, 1].max():.6f}]")
    
    # 诊断
    print("\n" + "="*80)
    print("🎯 坐标系统诊断")
    print("="*80)
    
    max_abs = all_xy.max()
    
    if max_abs > 100:
        print(f"❌ 绝对坐标（像素）: max={max_abs:.2f}")
        print("   → xy_loss计算错误！")
    elif max_abs > 10:
        print(f"⚠️  坐标范围异常: max={max_abs:.2f}")
    elif max_abs > 2:
        print(f"⚠️  坐标范围偏大: max={max_abs:.2f}")
    else:
        print(f"✅ 归一化坐标（正常）: max={max_abs:.6f} < 2")
        print("   → ft_coeffs的xy是归一化坐标[0,1]")
        print("   → 与bbox坐标系统一致")
        print("   → xy_loss的坐标匹配是正常的")
    
    print("\n" + "="*80)
    print("💡 结论")
    print("="*80)
    
    if max_abs < 2:
        print("✅ ft_coeffs的xy坐标系统正常（归一化[0,1]）")
        print("✅ 不是坐标系统导致的Precision波动")
        print("\n🔍 真正原因可能是：")
        print("   1. Simplified Matching的k-NN随机性（na=3放大效应）")
        print("   2. Fourier Coef Loss的归一化问题")
        print("   3. EMA-BN同步不完全（虽然已修复）")
        print("   4. 其他未知因素")
    else:
        print(f"❌ 坐标范围异常：{max_abs:.2f}")
        print("   → 需要修复坐标转换逻辑")
    
    print("\n" + "="*80)

if __name__ == '__main__':
    test_ft_generation()

