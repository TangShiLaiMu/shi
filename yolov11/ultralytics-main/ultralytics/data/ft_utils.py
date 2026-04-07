"""
傅里叶系数工具函数
从 yolov5-ft-polyiou_simple 移植
"""

import numpy as np
from pathlib import Path


def img2ft_paths(img_paths):
    """
    将图像路径转换为.ft标签路径
    
    Args:
        img_paths: 图像路径列表
    
    Returns:
        list: .ft文件路径列表
    """
    sa, sb = f'{Path("/").joinpath(*img_paths[0].split("/")[-2:])}', 'labels'
    return [sb.join(x.rsplit(sa, 1)).rsplit('.', 1)[0] + '.ft' for x in img_paths]


def compute_coefficients(xy, terms=10, interp=True):
    """
    计算傅里叶系数（从bbox2ft.py移植）
    
    Args:
        xy: [x0,y0,x1,y1,...] 归一化坐标或 numpy array
        terms: 傅里叶系数项数
        interp: 是否插值
    
    Returns:
        list: [a0,c0,a1,b1,c1,d1,...,a_terms,b_terms,c_terms,d_terms]
    """
    if isinstance(xy, list):
        xy = np.array(xy, dtype=np.float32)
    
    x = xy[0::2].astype(np.float32)
    y = xy[1::2].astype(np.float32)
    
    if interp:
        x = np.concatenate([x, [x[0]]], dtype=np.float32)
        y = np.concatenate([y, [y[0]]], dtype=np.float32)
        ori = np.linspace(0, 1, x.shape[0], endpoint=True)
        gap = np.linspace(0, 1, terms * 2, endpoint=False)
        x = np.interp(gap, ori, x)
        y = np.interp(gap, ori, y)
    
    N = len(x)
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)

    a0 = 1./N * np.sum(x)
    c0 = 1./N * np.sum(y)

    an = np.zeros(1 + terms, dtype=np.float32)
    bn = np.zeros(1 + terms, dtype=np.float32)
    cn = np.zeros(1 + terms, dtype=np.float32)
    dn = np.zeros(1 + terms, dtype=np.float32)

    # 只计算到 terms
    up = min(terms, N // 2)
    for k in range(1, up + 1):
        an[k] = 2.0 / N * np.sum(x * np.cos(k * t))
        bn[k] = 2.0 / N * np.sum(x * np.sin(k * t))
        cn[k] = 2.0 / N * np.sum(y * np.cos(k * t))
        dn[k] = 2.0 / N * np.sum(y * np.sin(k * t))

    # 输出 [a0,c0,a1,b1,c1,d1,...,a_terms,b_terms,c_terms,d_terms]
    out = [a0, c0]
    for k in range(1, terms + 1):
        out += [an[k], bn[k], cn[k], dn[k]]
    return out


def load_ft_coeffs(lb_file, ft_file, l, ft_coef):
    """
    加载傅里叶系数
    如果.ft文件不存在或格式错误，自动从bbox生成
    
    Args:
        lb_file: 标签文件路径
        ft_file: .ft文件路径
        l: bbox标签 numpy array [n, 5] (class, x, y, w, h)
        ft_coef: 傅里叶系数项数
    
    Returns:
        numpy array: [n, 2 + 4*ft_coef] 傅里叶系数
    """
    ft_flag = False  # 是否需要重新生成FT系数
    
    # 尝试读取.ft文件
    if ft_file is not None and Path(ft_file).exists():
        try:
            with open(ft_file, 'r') as f:
                # 跳过第一列（class_id），只取傅里叶系数
                ft = [x.split()[1:] for x in f.read().strip().splitlines() if len(x)]
                if len(ft) > 0:
                    file_ft_len = len(ft[0])
                    expected_ft_len = 2 + 4 * ft_coef
                    
                    if file_ft_len == expected_ft_len:
                        ft_flag = False  # 完全匹配，直接使用
                    elif file_ft_len < expected_ft_len:
                        # 文件维度不足：用零补齐（高阶系数为0）
                        # 这适用于旧的 ft_coef=4(18维) 文件在 ft_coef=6(26维) 模式下加载
                        ft_flag = False
                        pad_len = expected_ft_len - file_ft_len
                        ft = [row + ['0.0'] * pad_len for row in ft]
                        if not hasattr(load_ft_coeffs, '_padded_warned'):
                            print(f"  ℹ️  [load_ft_coeffs] .ft文件维度不足: 文件={file_ft_len}, 需要={expected_ft_len}, 用零补齐高阶项")
                            load_ft_coeffs._padded_warned = True
                    else:
                        # 文件维度超出预期：截断
                        ft_flag = False
                        ft = [row[:expected_ft_len] for row in ft]
                else:
                    ft_flag = True  # 文件为空
        except Exception as e:
            ft_flag = True  # 读取失败
    else:
        ft_flag = True  # 文件不存在
    
    # 如果需要重新生成，从bbox计算
    if ft_flag:
        if not hasattr(load_ft_coeffs, '_bbox_gen_count'):
            load_ft_coeffs._bbox_gen_count = 0
        load_ft_coeffs._bbox_gen_count += 1
        
        if load_ft_coeffs._bbox_gen_count <= 3:  # 只打印前3次
            print(f"  ⚠️  从bbox生成矩形傅里叶系数（第{load_ft_coeffs._bbox_gen_count}次）")
            print(f"      文件: {Path(ft_file).name if ft_file else 'None'}")
            print(f"      原因: .ft文件{'不存在' if not Path(ft_file).exists() else '维度不匹配'}")
        
        ft = []
        for i in range(l.shape[0]):
            # 从bbox生成矩形四个顶点
            xc, yc, w, h = float(l[i][1]), float(l[i][2]), float(l[i][3]), float(l[i][4])
            # 矩形四个顶点（逆时针）
            ft_p = [
                xc - w / 2, yc - h / 2,  # 左上
                xc + w / 2, yc - h / 2,  # 右上
                xc + w / 2, yc + h / 2,  # 右下
                xc - w / 2, yc + h / 2,  # 左下
            ]
            # 计算傅里叶系数
            ft.append(compute_coefficients(ft_p, terms=ft_coef, interp=True))
        # 保证空目标时返回 (0, ft_length) 而非 (0,)
        ft_length = 2 + 4 * ft_coef
        ft = np.array(ft, dtype=np.float32).reshape(-1, ft_length)  # [n, 2 + 4*ft_coef]
    else:
        # 从文件读取的数据转换为numpy array
        if not hasattr(load_ft_coeffs, '_file_load_count'):
            load_ft_coeffs._file_load_count = 0
        load_ft_coeffs._file_load_count += 1
        
        if load_ft_coeffs._file_load_count <= 3:  # 只打印前3次
            print(f"  ✅ 从.ft文件加载真实轮廓数据（第{load_ft_coeffs._file_load_count}次）")
            print(f"      文件: {Path(ft_file).name if ft_file else 'None'}")
            print(f"      维度: {len(ft[0])} (ft_coef={(len(ft[0])-2)//4})")
        
        ft = np.array(ft, dtype=np.float32)
    
    # 确保维度正确
    if ft.shape[-1] > 2 + 4 * ft_coef:
        ft = ft[:, :2 + 4 * ft_coef]
    
    return ft

