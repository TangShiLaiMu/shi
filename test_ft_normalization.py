"""
测试ft_coeffs的归一化流程
"""
import numpy as np

def test_normalize_denormalize():
    """测试归一化和反归一化是否正确"""
    print("="*80)
    print("测试ft_coeffs归一化流程")
    print("="*80)
    
    # 模拟初始归一化ft_coeffs (来自.ft文件)
    ft_coeffs_norm = np.array([
        [0.5, 0.5, 0.1, 0.1, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01],  # 中心在图像中央
    ], dtype=np.float32)
    
    print(f"\n1️⃣ 初始归一化ft_coeffs:")
    print(f"   shape: {ft_coeffs_norm.shape}")
    print(f"   a0={ft_coeffs_norm[0, 0]:.3f}, c0={ft_coeffs_norm[0, 1]:.3f}")
    print(f"   范围: [{ft_coeffs_norm.min():.3f}, {ft_coeffs_norm.max():.3f}]")
    
    # Mosaic: 反归一化 (像素坐标)
    nw, nh = 640, 640
    padw, padh = 0, 0
    
    ft_coeffs_pixel = ft_coeffs_norm.copy()
    ft_coeffs_pixel[:, 0] = nw * ft_coeffs_pixel[:, 0] + padw
    ft_coeffs_pixel[:, 1] = nh * ft_coeffs_pixel[:, 1] + padh
    
    # 系数部分
    n_coef = (ft_coeffs_pixel.shape[1] - 2) // 4
    scale_pattern = np.array([nw, nw, nh, nh])
    scale_array = np.tile(scale_pattern, n_coef)
    ft_coeffs_pixel[:, 2:] = ft_coeffs_pixel[:, 2:] * scale_array
    
    print(f"\n2️⃣ Mosaic反归一化（像素坐标）:")
    print(f"   a0={ft_coeffs_pixel[0, 0]:.1f}, c0={ft_coeffs_pixel[0, 1]:.1f}")
    print(f"   范围: [{ft_coeffs_pixel.min():.1f}, {ft_coeffs_pixel.max():.1f}]")
    
    # RandomPerspective: 归一化回去
    h, w = 640, 640
    ft_coeffs_renorm = ft_coeffs_pixel.copy()
    ft_coeffs_renorm[:, 0] /= w
    ft_coeffs_renorm[:, 1] /= h
    
    # 系数部分
    scale_pattern = np.array([1/w, 1/w, 1/h, 1/h])
    scale_array = np.tile(scale_pattern, n_coef)
    ft_coeffs_renorm[:, 2:] *= scale_array
    
    print(f"\n3️⃣ RandomPerspective重新归一化:")
    print(f"   a0={ft_coeffs_renorm[0, 0]:.3f}, c0={ft_coeffs_renorm[0, 1]:.3f}")
    print(f"   范围: [{ft_coeffs_renorm.min():.3f}, {ft_coeffs_renorm.max():.3f}]")
    
    # 验证
    diff = np.abs(ft_coeffs_norm - ft_coeffs_renorm).max()
    print(f"\n✅ 验证: 最大差异 = {diff:.6f}")
    
    if diff < 1e-6:
        print("✅ 归一化循环正确！")
    else:
        print(f"❌ 归一化有误差: {diff:.6f}")
    
    print("="*80)

if __name__ == "__main__":
    test_normalize_denormalize()




