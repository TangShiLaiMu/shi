# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶变换工具模块，用于YOLOv8的傅里叶检测功能"""

import numpy as np
import torch
import cv2
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Union
import math


def compute_fourier_coefficients(x: np.ndarray, y: np.ndarray, terms: int = 8) -> List[np.ndarray]:
    """
    计算轮廓的傅里叶系数
    
    Args:
        x (np.ndarray): x坐标数组
        y (np.ndarray): y坐标数组
        terms (int): 傅里叶项数
        
    Returns:
        List[np.ndarray]: [an, bn, cn, dn] 傅里叶系数列表
    """
    # 输入验证
    if not isinstance(x, np.ndarray) or not isinstance(y, np.ndarray):
        raise TypeError("x和y必须是numpy数组")
    
    if len(x) != len(y):
        raise ValueError("x和y数组长度必须相同")
    
    N = len(x)
    if N < 4:
        raise ValueError("轮廓点数必须大于等于4")
    
    if terms < 1:
        raise ValueError("傅里叶项数必须大于等于1")
    
    # 确保输入数据类型为float
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    
    # 计算直流分量
    a0 = 1./N * np.sum(x)
    c0 = 1./N * np.sum(y)
    
    an, bn, cn, dn = [a0], [0], [c0], [0]
    
    # 计算傅里叶项数，确保不超过数据点数的限制
    ft_terms = max(min(terms, int(0.8*N)), 4)
    
    for k in range(1, ft_terms):
        an.append(2./N * np.sum(x * np.cos(k*t)))
        bn.append(2./N * np.sum(x * np.sin(k*t)))
        cn.append(2./N * np.sum(y * np.cos(k*t)))
        dn.append(2./N * np.sum(y * np.sin(k*t)))
    
    # 填充剩余项为0
    for k in range(ft_terms, terms):
        an.append(0)
        bn.append(0)
        cn.append(0)
        dn.append(0)
    
    # 确保返回的是numpy数组
    return [np.array(an), np.array(bn), np.array(cn), np.array(dn)]


def generate_fourier_curve(coeffs: List[np.ndarray], terms: int, num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    根据傅里叶系数生成轮廓曲线
    
    Args:
        coeffs (List[np.ndarray]): 傅里叶系数 [an, bn, cn, dn]
        terms (int): 使用的项数
        num_points (int): 生成的点数
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (x坐标, y坐标)
    """
    # 输入验证
    if not isinstance(coeffs, list) or len(coeffs) != 4:
        raise ValueError("coeffs必须是包含4个numpy数组的列表")
    
    if not all(isinstance(c, np.ndarray) for c in coeffs):
        raise ValueError("coeffs中的所有元素必须是numpy数组")
    
    if terms < 1:
        raise ValueError("terms必须大于等于1")
    
    if num_points < 10:
        raise ValueError("num_points必须大于等于10")
    
    an, bn, cn, dn = coeffs
    n_coeffs = len(an)
    
    if terms > n_coeffs:
        terms = n_coeffs
    
    theta = np.linspace(0, 2*np.pi, num_points)
    
    # 使用向量化操作提高效率
    x_approx = np.zeros(num_points)
    y_approx = np.zeros(num_points)
    
    for i in range(terms):
        x_approx += an[i] * np.cos(i*theta) + bn[i] * np.sin(i*theta)
        y_approx += cn[i] * np.cos(i*theta) + dn[i] * np.sin(i*theta)
    
    return x_approx, y_approx


def is_point_inside_fourier_curve(x0: float, y0: float, fourier_coeffs: np.ndarray) -> bool:
    """
    判断点 (x0, y0) 是否在由傅里叶级数描述的闭合曲线内部
    
    Args:
        x0 (float): 待判定点的x坐标
        y0 (float): 待判定点的y坐标
        fourier_coeffs (np.ndarray): 傅里叶系数数组，shape为 [4n-2]
        
    Returns:
        bool: 如果点在闭合曲线内部，返回True；否则返回False
    """
    # 解析傅里叶系数
    n = (len(fourier_coeffs) + 2) // 4
    a = np.zeros(n)
    b = np.zeros(n)
    c = np.zeros(n)
    d = np.zeros(n)
    
    a[0] = fourier_coeffs[0]
    c[0] = fourier_coeffs[1]
    
    for i in range(1, n):
        a[i] = fourier_coeffs[2 + 4 * (i - 1)]
        b[i] = fourier_coeffs[3 + 4 * (i - 1)]
        c[i] = fourier_coeffs[4 + 4 * (i - 1)]
        d[i] = fourier_coeffs[5 + 4 * (i - 1)]
    
    # 待判定的点
    z0 = x0 + 1j * y0
    
    def fourier_series_curve(t):
        X = np.sum([a[i] * np.cos(i * t) + b[i] * np.sin(i * t) for i in range(n)])
        Y = np.sum([c[i] * np.cos(i * t) + d[i] * np.sin(i * t) for i in range(n)])
        return X, Y
    
    def fourier_series_derivative(t):
        X_prime = np.sum([i * (-a[i] * np.sin(i * t) + b[i] * np.cos(i * t)) for i in range(n)])
        Y_prime = np.sum([i * (-c[i] * np.sin(i * t) + d[i] * np.cos(i * t)) for i in range(n)])
        return X_prime, Y_prime
    
    def integrand(t):
        X, Y = fourier_series_curve(t)
        X_prime, Y_prime = fourier_series_derivative(t)
        z = X + 1j * Y
        dz_dt = X_prime + 1j * Y_prime
        
        # 添加安全检查，避免除零错误
        denominator = z - z0
        if abs(denominator) < 1e-10:  # 如果分母接近0，返回0
            return 0.0
        
        return dz_dt / denominator
    
    # 数值积分计算包围数
    try:
        from scipy import integrate
        # 使用更稳定的积分方法，增加积分点数和容差
        W_real, _ = integrate.quad(lambda t: integrand(t).real, 0, 2*np.pi, 
                                  limit=200, epsabs=1e-8, epsrel=1e-8)
        W_imag, _ = integrate.quad(lambda t: integrand(t).imag, 0, 2*np.pi, 
                                  limit=200, epsabs=1e-8, epsrel=1e-8)
        W = (W_real + 1j * W_imag) / (2*np.pi * 1j)
        WA = abs(W)
        
        # 使用更宽松的阈值，因为数值积分可能有误差
        return WA > 0.001
    except ImportError:
        # 如果没有scipy，使用简化的判断方法
        return _simple_point_inside_check(fourier_coeffs, x0, y0)
    except Exception:
        # 如果积分失败，回退到简化方法
        return _simple_point_inside_check(fourier_coeffs, x0, y0)


def _simple_point_inside_check(fourier_coeffs: np.ndarray, x0: float, y0: float) -> bool:
    """
    简化的点内判断方法（当没有scipy时使用）
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        x0 (float): 点的x坐标
        y0 (float): 点的y坐标
        
    Returns:
        bool: 是否在内部
    """
    # 生成轮廓点
    x_curve, y_curve = generate_fourier_curve_from_coeffs(fourier_coeffs)
    
    # 使用OpenCV的pointPolygonTest
    contour = np.column_stack([x_curve, y_curve]).astype(np.float32)
    result = cv2.pointPolygonTest(contour, (x0, y0), False)
    
    return result >= 0


def generate_fourier_curve_from_coeffs(fourier_coeffs: np.ndarray, num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    从傅里叶系数生成轮廓曲线
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数数组
        num_points (int): 生成的点数
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (x坐标, y坐标)
    """
    t = np.linspace(0, 2*np.pi, num_points)
    curve_x = np.zeros(num_points)
    curve_y = np.zeros(num_points)
    
    for i in range(num_points):
        x, y = 0, 0
        for k in range(len(fourier_coeffs) // 2):
            x += fourier_coeffs[2*k] * np.cos(k * t[i]) - fourier_coeffs[2*k + 1] * np.sin(k * t[i])
            y += fourier_coeffs[2*k] * np.sin(k * t[i]) + fourier_coeffs[2*k + 1] * np.cos(k * t[i])
        curve_x[i] = x
        curve_y[i] = y
    
    return curve_x, curve_y


def render_fourier_curve_on_image(image: np.ndarray, fourier_coeffs: np.ndarray, 
                                class_id: int, colors: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
    """
    在图像上渲染傅里叶轮廓曲线
    
    Args:
        image (np.ndarray): 输入图像
        fourier_coeffs (np.ndarray): 傅里叶系数
        class_id (int): 类别ID
        colors (Optional[List[Tuple[int, int, int]]]): 颜色列表
        
    Returns:
        np.ndarray: 渲染后的图像
    """
    if colors is None:
        colors = [
            (255, 0, 0),     # 蓝色
            (0, 255, 0),     # 绿色
            (0, 0, 255),     # 红色
            (255, 255, 0),   # 青色
            (255, 0, 255),   # 品红色
            (0, 255, 255),   # 黄色
            (255, 255, 255), # 白色
        ]
    
    # 生成轮廓曲线
    x_curve, y_curve = generate_fourier_curve_from_coeffs(fourier_coeffs)
    
    # 转换为整数坐标
    points = np.column_stack([x_curve, y_curve]).astype(np.int32)
    
    # 选择颜色
    color = colors[class_id % len(colors)]
    
    # 绘制轮廓
    cv2.polylines(image, [points], True, color, 2)
    
    return image


def fourier_coeffs_to_bbox(fourier_coeffs: np.ndarray) -> Tuple[int, int, int, int]:
    """
    从傅里叶系数计算边界框
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        
    Returns:
        Tuple[int, int, int, int]: (x_min, y_min, x_max, y_max)
    """
    x_curve, y_curve = generate_fourier_curve_from_coeffs(fourier_coeffs)
    
    x_min, x_max = int(np.min(x_curve)), int(np.max(x_curve))
    y_min, y_max = int(np.min(y_curve)), int(np.max(y_curve))
    
    return x_min, y_min, x_max, y_max


def normalize_fourier_coeffs(fourier_coeffs: np.ndarray, scale_factor: float = 1.0) -> np.ndarray:
    """
    归一化傅里叶系数
    
    Args:
        fourier_coeffs (np.ndarray): 输入傅里叶系数
        scale_factor (float): 缩放因子
        
    Returns:
        np.ndarray: 归一化后的系数
    """
    return fourier_coeffs * scale_factor


def fourier_coeffs_to_tensor(fourier_coeffs: np.ndarray) -> torch.Tensor:
    """
    将傅里叶系数转换为PyTorch张量
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        
    Returns:
        torch.Tensor: PyTorch张量
    """
    return torch.from_numpy(fourier_coeffs).float()


def tensor_to_fourier_coeffs(tensor: torch.Tensor) -> np.ndarray:
    """
    将PyTorch张量转换为傅里叶系数
    
    Args:
        tensor (torch.Tensor): PyTorch张量
        
    Returns:
        np.ndarray: 傅里叶系数
    """
    return tensor.detach().cpu().numpy()


def visualize_fourier_spectrum(fourier_coeffs: np.ndarray, title: str = "傅里叶频谱") -> None:
    """
    可视化傅里叶频谱
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        title (str): 图表标题
    """
    # 计算幅度谱
    n = (len(fourier_coeffs) + 2) // 4
    magnitudes = []
    
    for i in range(n):
        if i == 0:
            mag = np.sqrt(fourier_coeffs[0]**2 + fourier_coeffs[1]**2)
        else:
            idx = 2 + 4 * (i - 1)
            mag = np.sqrt(fourier_coeffs[idx]**2 + fourier_coeffs[idx+1]**2 + 
                         fourier_coeffs[idx+2]**2 + fourier_coeffs[idx+3]**2)
        magnitudes.append(mag)
    
    # 绘制频谱
    plt.figure(figsize=(10, 6))
    plt.plot(range(n), magnitudes, 'bo-')
    plt.xlabel('频率分量')
    plt.ylabel('幅度')
    plt.title(title)
    plt.grid(True)
    plt.show()


def compute_power_spectral_density(fourier_coeffs: np.ndarray, fs: float = 1.0, normalize: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    计算功率谱密度（PSD）。
    
    设系数按 [a0, c0, a1, b1, c1, d1, a2, b2, c2, d2, ...] 排列，对每一阶 k>0 的幅度
    M_k = sqrt(a_k^2 + b_k^2 + c_k^2 + d_k^2)，功率可近似为 P_k = M_k^2 / 2。
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数，长度为 2 + 4*n。
        fs (float): 采样频率，用于生成频率坐标轴。
        normalize (bool): 是否对 PSD 进行归一化（总功率归一为1）。
    
    Returns:
        Tuple[np.ndarray, np.ndarray]: (freqs, psd)，freqs 为频率刻度（从 0..n），psd 为对应功率谱密度。
    """
    if not isinstance(fourier_coeffs, np.ndarray):
        fourier_coeffs = np.asarray(fourier_coeffs)

    n = (len(fourier_coeffs) + 2) // 4  # 项数（含直流项）
    if n < 1:
        return np.array([]), np.array([])

    psd = np.zeros(n, dtype=np.float64)
    # 直流项功率（可选）：DC 分量 a0,c0
    a0, c0 = fourier_coeffs[0], fourier_coeffs[1]
    psd[0] = (a0 * a0 + c0 * c0)

    for k in range(1, n):
        idx = 2 + 4 * (k - 1)
        ak, bk, ck, dk = fourier_coeffs[idx:idx + 4]
        mag2 = ak * ak + bk * bk + ck * ck + dk * dk
        psd[k] = 0.5 * mag2

    if normalize and psd.sum() > 0:
        psd = psd / psd.sum()

    # 频率轴：均匀阶数，对应 0..n-1，再依据 fs 线性映射
    freqs = np.arange(n, dtype=np.float64) * (fs / max(n - 1, 1))
    return freqs, psd


def detect_occlusion_by_power_spectrum(fourier_coeffs: np.ndarray, threshold: float = 0.1) -> Tuple[bool, float]:
    """
    通过功率谱检测遮挡
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        threshold (float): 遮挡检测阈值
        
    Returns:
        Tuple[bool, float]: (是否被遮挡, 遮挡程度)
    """
    freqs, psd = compute_power_spectral_density(fourier_coeffs, normalize=True)
    
    if len(psd) < 3:
        return False, 0.0
    
    # 计算高频成分的功率比例
    high_freq_power = np.sum(psd[3:])  # 从第4阶开始算高频
    total_power = np.sum(psd)
    
    if total_power == 0:
        return False, 0.0
    
    occlusion_ratio = high_freq_power / total_power
    is_occluded = occlusion_ratio < threshold
    
    return is_occluded, occlusion_ratio


def complete_occluded_contour(fourier_coeffs: np.ndarray, completion_method: str = "interpolation") -> np.ndarray:
    """
    补全被遮挡的轮廓
    
    Args:
        fourier_coeffs (np.ndarray): 原始傅里叶系数
        completion_method (str): 补全方法 ("interpolation", "smoothing", "extrapolation")
        
    Returns:
        np.ndarray: 补全后的傅里叶系数
    """
    n = (len(fourier_coeffs) + 2) // 4
    
    if completion_method == "interpolation":
        # 插值补全：使用低阶系数插值高阶系数
        completed_coeffs = fourier_coeffs.copy()
        
        # 对高阶系数进行平滑插值
        for i in range(3, n):
            if i < len(completed_coeffs) // 4:
                idx = 2 + 4 * (i - 1)
                # 使用低阶系数的加权平均
                weight = 1.0 / i
                completed_coeffs[idx:idx+4] *= weight
        
        return completed_coeffs
    
    elif completion_method == "smoothing":
        # 平滑补全：对系数进行平滑处理
        completed_coeffs = fourier_coeffs.copy()
        
        # 对高阶系数进行平滑
        for i in range(2, n):
            if i < len(completed_coeffs) // 4:
                idx = 2 + 4 * (i - 1)
                # 使用高斯平滑
                sigma = 1.0 / (i + 1)
                noise = np.random.normal(0, sigma, 4)
                completed_coeffs[idx:idx+4] += noise
        
        return completed_coeffs
    
    elif completion_method == "extrapolation":
        # 外推补全：基于低阶系数外推高阶系数
        completed_coeffs = fourier_coeffs.copy()
        
        # 基于低阶系数的趋势外推
        for i in range(3, n):
            if i < len(completed_coeffs) // 4:
                idx = 2 + 4 * (i - 1)
                # 使用指数衰减
                decay = np.exp(-i * 0.5)
                completed_coeffs[idx:idx+4] *= decay
        
        return completed_coeffs
    
    else:
        return fourier_coeffs


def fourier_contour_to_mask(fourier_coeffs: np.ndarray, image_shape: Tuple[int, int], 
                          num_points: int = 100) -> np.ndarray:
    """
    将傅里叶轮廓转换为掩膜
    
    Args:
        fourier_coeffs (np.ndarray): 傅里叶系数
        image_shape (Tuple[int, int]): 图像形状 (height, width)
        num_points (int): 轮廓点数
        
    Returns:
        np.ndarray: 二值掩膜
    """
    height, width = image_shape
    
    # 生成轮廓点
    x_curve, y_curve = generate_fourier_curve_from_coeffs(fourier_coeffs, num_points)
    
    # 转换为整数坐标并限制在图像范围内
    x_curve = np.clip(x_curve, 0, width - 1).astype(np.int32)
    y_curve = np.clip(y_curve, 0, height - 1).astype(np.int32)
    
    # 创建掩膜
    mask = np.zeros((height, width), dtype=np.uint8)
    
    # 绘制轮廓
    points = np.column_stack([x_curve, y_curve])
    cv2.fillPoly(mask, [points], 255)
    
    return mask
