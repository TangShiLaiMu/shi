#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
为PPE数据集生成FT标签
使用 yolov5-ft-polyiou_simple/tools/fft/bbox2ft.py 的核心算法
"""

import sys
sys.path.append('yolov5-ft-polyiou_simple/tools/fft')

from pathlib import Path
import numpy as np
from tqdm import tqdm

def compute_coefficients_interp(xy, terms=10, interp=True):
    """
    计算傅里叶系数（从bbox2ft.py复制）
    
    Args:
        xy: [x0,y0,x1,y1,...] 归一化坐标
        terms: 傅里叶系数项数
        interp: 是否插值
    
    Returns:
        list: [a0,c0,a1,b1,c1,d1,...,a_terms,b_terms,c_terms,d_terms]
    """
    x = np.array(xy[0::2], dtype=np.float32)
    y = np.array(xy[1::2], dtype=np.float32)
    
    if interp:
        x = np.concatenate([x, [x[0]]], dtype=np.float32)
        y = np.concatenate([y, [y[0]]], dtype=np.float32)
        ori = np.linspace(0, 1, x.shape[0], endpoint=True)
        gap = np.linspace(0, 1, terms * 2, endpoint=False)
        x = np.interp(gap, ori, x)
        y = np.interp(gap, ori, y)
    
    N = len(x)
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)

    a0 = np.sum(x) / N
    c0 = np.sum(y) / N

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


def yolo_txt_to_ft(txt_path: Path, terms: int):
    """
    将YOLO格式的.txt标签转换为.ft标签
    
    Args:
        txt_path: .txt标签文件路径
        terms: 傅里叶系数项数（与模型中的ft_coef一致）
    """
    if not txt_path.exists():
        return
    
    lines = [l.strip() for l in txt_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    ft_lines = []
    
    for ln in lines:
        cols = ln.split()
        if len(cols) < 5:
            continue
        
        cls_id = int(float(cols[0]))
        cx, cy, w, h = map(float, cols[1:5])  # 归一化 [0,1]
        
        # 矩形四点（归一化坐标，逆时针）
        hull = [
            cx - w / 2, cy - h / 2,  # 左上
            cx + w / 2, cy - h / 2,  # 右上
            cx + w / 2, cy + h / 2,  # 右下
            cx - w / 2, cy + h / 2,  # 左下
        ]
        
        # 计算傅里叶系数
        coefs = compute_coefficients_interp(hull, terms=terms, interp=True)
        
        # 格式：class_id a0 c0 a1 b1 c1 d1 ...
        ft_lines.append('{} {}'.format(cls_id, ' '.join(f'{v:.8f}' for v in coefs)))

    # 保存.ft文件
    if ft_lines:
        ft_path = txt_path.with_suffix('.ft')
        ft_path.write_text('\n'.join(ft_lines), encoding='utf-8')


def main():
    print("="*80)
    print("🔄 PPE数据集 - 生成FT标签")
    print("="*80)
    
    # 配置参数
    labels_dir = Path("datasets/labels")
    terms = 4  # 与 yolov8-EdgeAware.yaml 中的 ft_coef 一致
    
    print(f"\n配置:")
    print(f"  标签目录: {labels_dir}")
    print(f"  傅里叶项数: {terms}")
    print(f"  输出维度: 2 + 4×{terms} = {2 + 4*terms} 维")
    print(f"  格式: class_id a0 c0 a1 b1 c1 d1 ... a{terms} b{terms} c{terms} d{terms}")
    
    # 检查目录
    if not labels_dir.exists():
        print(f"\n❌ 错误: 标签目录不存在: {labels_dir}")
        return
    
    # 查找所有.txt文件
    txt_files = list(labels_dir.glob("*.txt"))
    print(f"\n找到 {len(txt_files)} 个.txt标签文件")
    
    if len(txt_files) == 0:
        print(f"❌ 错误: {labels_dir} 中没有.txt文件")
        return
    
    # 转换
    print(f"\n开始转换...")
    success_count = 0
    
    for txt_path in tqdm(txt_files, desc="生成FT标签"):
        try:
            yolo_txt_to_ft(txt_path, terms=terms)
            success_count += 1
        except Exception as e:
            print(f"\n⚠️  转换失败: {txt_path.name} - {e}")
    
    print(f"\n✅ 转换完成！")
    print(f"  成功: {success_count}/{len(txt_files)} 个文件")
    
    # 验证结果
    ft_files = list(labels_dir.glob("*.ft"))
    print(f"  生成: {len(ft_files)} 个.ft文件")
    
    # 显示示例
    if ft_files:
        sample_ft = ft_files[0]
        print(f"\n📄 示例.ft文件: {sample_ft.name}")
        with open(sample_ft, 'r') as f:
            lines = f.readlines()[:3]
            for i, line in enumerate(lines, 1):
                parts = line.strip().split()
                print(f"  行{i}: class={parts[0]}, 傅里叶系数数量={len(parts)-1} (期望{2+4*terms})")
    
    print(f"\n" + "="*80)
    print(f"✅ FT标签生成完成！")
    print(f"\n下一步:")
    print(f"  1. 修改 datasets/safe.yaml，添加:")
    print(f"     ft_coef: {terms}")
    print(f"     lamda: 1.2")
    print(f"     d0: 2.2")
    print(f"  2. 重新训练模型")
    print("="*80)


if __name__ == '__main__':
    main()

