#!/usr/bin/env python3
"""
混合生成标注文件：
1. 从JSON生成.ft文件（Fourier系数）
2. 从F:\PPE1\train\labels复制.txt文件（bbox）
"""

import json
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat


def compute_coefficients_interp(xy, terms=2, interp=True, return_list=False):
    """计算傅里叶系数"""
    x = np.array(xy[0::2])
    y = np.array(xy[1::2])
    if interp:
        x = np.concatenate([x, [x[0]]], dtype=np.float32)
        y = np.concatenate([y, [y[0]]], dtype=np.float32)
        ori = np.linspace(0, 1, x.shape[0], endpoint=True)
        gap = np.linspace(0, 1, terms*2, endpoint=False)
        x = np.interp(gap, ori, x)
        y = np.interp(gap, ori, y)
    N = len(x)
    t = np.linspace(0, 2*np.pi, N, endpoint=False)
    a0 = 1./N * sum(x)
    c0 = 1./N * sum(y)
    
    an, bn, cn, dn = [np.zeros(1 + terms) for i in range(4)]
    
    for k in range(1, (N // 2) + 1):
        if k > terms:
            break
        an[k] = 2./N * sum(x * np.cos(k*t))
        bn[k] = 2./N * sum(x * np.sin(k*t))
        cn[k] = 2./N * sum(y * np.cos(k*t))
        dn[k] = 2./N * sum(y * np.sin(k*t))
    
    if return_list:
        list_coef = [a0, c0]
        for k in range(1, an.shape[0]):
            list_coef.append(an[k])
            list_coef.append(bn[k])
            list_coef.append(cn[k])
            list_coef.append(dn[k])
        return list_coef
    
    an[0] = a0
    cn[0] = c0
    return (an,bn,cn,dn), (x,y)


def process_single_json(args):
    """处理单个JSON文件，生成.ft文件"""
    json_file, image_dir, output_dir, txt_source_dir, terms = args
    
    try:
        # 读取JSON
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图片尺寸
        w = data.get('imageWidth', 0)
        h = data.get('imageHeight', 0)
        
        if w == 0 or h == 0:
            # 尝试从图片读取
            img_name = data.get('imagePath', json_file.stem + '.jpg')
            img_path = image_dir / img_name
            if not img_path.exists():
                for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                    img_path = image_dir / (json_file.stem + ext)
                    if img_path.exists():
                        break
            
            if img_path.exists():
                img = cv2.imread(str(img_path))
                if img is not None:
                    h, w = img.shape[:2]
        
        if w == 0 or h == 0:
            return f"❌ {json_file.name}: 无法获取图片尺寸"
        
        shapes = data.get('shapes', [])
        if not shapes:
            return f"⚠️  {json_file.name}: 没有标注"
        
        ft_labels = []
        
        for shape in shapes:
            label = shape.get('label', '').strip()
            points = shape.get('points', [])
            
            if len(points) < 3:
                continue
            
            # 转换为numpy数组
            points_np = np.array(points, dtype=np.float32)
            
            # 计算凸包
            hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
            hull = hull.reshape(-1, 2)
            
            # 归一化坐标
            hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            
            # 计算Fourier系数
            hull_ft = np.array(compute_coefficients_interp(
                hull_norm, terms=terms, return_list=True
            )).astype(np.float32)
            
            # 格式化输出（暂时用类别0，后续会被txt替换）
            hull_str = [f'{x:.8f}' for x in hull_ft]
            ft_labels.append(f'0 {" ".join(hull_str)}')
        
        if not ft_labels:
            return f"⚠️  {json_file.name}: 没有有效标注"
        
        # 保存.ft文件
        ft_path = output_dir / (json_file.stem + '.ft')
        with open(ft_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ft_labels))
        
        # 复制对应的.txt文件
        txt_source = txt_source_dir / (json_file.stem + '.txt')
        txt_dest = output_dir / (json_file.stem + '.txt')
        
        if txt_source.exists():
            shutil.copy2(txt_source, txt_dest)
            return None  # 成功
        else:
            return f"⚠️  {json_file.name}: 缺少对应的.txt文件"
        
    except Exception as e:
        return f"❌ {json_file.name}: {e}"


def main():
    print("=" * 80)
    print("🔧 混合生成标注文件")
    print("=" * 80)
    
    # 配置路径
    json_dir = Path(r'F:\PPE1\calibration_dataset\train\labels')  # JSON文件目录 ✅ 已确认：4859个文件
    image_dir = Path(r'F:\PPE1\calibration_dataset\train\images')  # 图片目录
    txt_source_dir = Path(r'F:\PPE1\train\labels')  # .txt源目录（7/8类别，更完整）
    output_dir = Path(r'F:\PPE1\calibration_dataset\train\labels_mixed')  # 输出目录
    
    terms = 4  # Fourier系数阶数（生成18维）
    
    print(f"\n【配置】")
    print(f"  JSON目录: {json_dir}")
    print(f"  图片目录: {image_dir}")
    print(f"  TXT源目录: {txt_source_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  Fourier阶数: {terms} (输出18维)")
    
    # 检查目录
    if not json_dir.exists():
        print(f"\n❌ JSON目录不存在: {json_dir}")
        # 尝试查找
        alternative = Path(r'F:\PPE1\calibration_dataset\train')
        json_files_alt = list(alternative.glob('*.json'))
        if json_files_alt:
            json_dir = alternative
            print(f"✅ 找到JSON文件: {json_dir} ({len(json_files_alt)}个)")
        else:
            print("请运行 find_json_files.py 查找JSON位置")
            return
    
    if not image_dir.exists():
        print(f"\n⚠️  图片目录不存在: {image_dir}")
        print("将尝试从JSON中读取图片尺寸")
    
    if not txt_source_dir.exists():
        print(f"\n❌ TXT源目录不存在: {txt_source_dir}")
        return
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 获取JSON文件列表
    json_files = list(json_dir.glob('*.json'))
    print(f"\n找到 {len(json_files)} 个JSON文件")
    
    if len(json_files) == 0:
        print("❌ 没有JSON文件！")
        return
    
    # 多进程处理
    print(f"\n开始处理...")
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                process_single_json,
                zip(json_files, repeat(image_dir), repeat(output_dir), 
                    repeat(txt_source_dir), repeat(terms))
            ),
            total=len(json_files),
            desc="转换"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n" + "=" * 80)
    print(f"📊 转换结果")
    print("=" * 80)
    print(f"  成功: {success}/{len(json_files)}")
    print(f"  失败: {len(errors)}/{len(json_files)}")
    
    if errors:
        print(f"\n前10个错误:")
        for error in errors[:10]:
            print(f"  {error}")
    
    # 检查生成的文件
    ft_files = list(output_dir.glob('*.ft'))
    txt_files = list(output_dir.glob('*.txt'))
    
    print(f"\n【输出统计】")
    print(f"  .ft文件: {len(ft_files)}个")
    print(f"  .txt文件: {len(txt_files)}个")
    
    if ft_files and txt_files:
        print(f"\n✅ 标注文件已生成到: {output_dir}")
        print(f"\n下一步:")
        print(f"  1. 将 {output_dir} 上传到远程服务器")
        print(f"  2. 替换 /root/autodl-tmp/calibration_dataset/train/labels")
        print(f"  3. 运行 count_all_bboxes.py 验证类别分布")
    
    print("=" * 80)


if __name__ == '__main__':
    main()

