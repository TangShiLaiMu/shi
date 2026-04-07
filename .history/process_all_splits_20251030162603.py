#!/usr/bin/env python3
"""
处理所有数据集分割（train和valid）：
1. 从JSON生成.ft文件
2. 从参考labels复制并修正.txt文件类别
"""

import json
import cv2
import shutil
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat
from collections import defaultdict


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
    json_file, image_dir, output_dir, ref_labels_dir, terms = args
    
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
        
        # 生成.ft文件
        ft_labels = []
        for shape in shapes:
            points = shape.get('points', [])
            if len(points) < 3:
                continue
            
            points_np = np.array(points, dtype=np.float32)
            hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
            hull = hull.reshape(-1, 2)
            hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            hull_ft = np.array(compute_coefficients_interp(
                hull_norm, terms=terms, return_list=True
            )).astype(np.float32)
            
            hull_str = [f'{x:.8f}' for x in hull_ft]
            ft_labels.append(f'0 {" ".join(hull_str)}')  # 临时类别0
        
        if not ft_labels:
            return f"⚠️  {json_file.name}: 没有有效标注"
        
        # 保存.ft文件
        ft_path = output_dir / (json_file.stem + '.ft')
        with open(ft_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ft_labels))
        
        # 从参考目录复制.txt文件
        ref_txt = ref_labels_dir / (json_file.stem + '.txt')
        if ref_txt.exists():
            target_txt = output_dir / (json_file.stem + '.txt')
            shutil.copy2(ref_txt, target_txt)
            
            # 立即修正.ft文件的类别
            with open(target_txt, 'r') as f:
                txt_lines = [l.strip() for l in f if l.strip()]
            
            ref_classes = []
            for line in txt_lines:
                parts = line.split()
                if len(parts) >= 5:
                    ref_classes.append(parts[0])
            
            # 更新.ft文件的类别
            ft_lines_new = []
            for i, line in enumerate(ft_labels[:len(ref_classes)]):
                parts = line.split()
                if len(parts) >= 3 and i < len(ref_classes):
                    parts[0] = ref_classes[i]
                    ft_lines_new.append(' '.join(parts))
                else:
                    ft_lines_new.append(line)
            
            # 重新写入.ft文件
            with open(ft_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ft_lines_new))
            
            return None  # 成功
        else:
            return f"⚠️  {json_file.name}: 缺少参考.txt文件"
        
    except Exception as e:
        return f"❌ {json_file.name}: {e}"


def process_split(split_name, base_dir):
    """处理单个数据集分割"""
    print("\n" + "=" * 80)
    print(f"🔄 处理 {split_name.upper()} 数据集")
    print("=" * 80)
    
    # 路径配置
    json_dir = base_dir / 'calibration_dataset' / split_name / 'labels'
    image_dir = base_dir / 'calibration_dataset' / split_name / 'images'
    ref_labels_dir = base_dir / split_name / 'labels'
    output_dir = base_dir / 'calibration_dataset' / split_name / 'labels_mixed'
    
    print(f"\n【配置】")
    print(f"  JSON目录: {json_dir}")
    print(f"  图片目录: {image_dir}")
    print(f"  参考labels: {ref_labels_dir}")
    print(f"  输出目录: {output_dir}")
    
    # 检查目录
    if not json_dir.exists():
        print(f"❌ JSON目录不存在: {json_dir}")
        return 0, 0
    
    if not ref_labels_dir.exists():
        print(f"❌ 参考labels目录不存在: {ref_labels_dir}")
        return 0, 0
    
    # 获取JSON文件
    json_files = list(json_dir.glob('*.json'))
    print(f"\n找到 {len(json_files)} 个JSON文件")
    
    if len(json_files) == 0:
        return 0, 0
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 多进程处理
    print(f"\n开始处理...")
    terms = 4
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                process_single_json,
                zip(json_files, repeat(image_dir), repeat(output_dir),
                    repeat(ref_labels_dir), repeat(terms))
            ),
            total=len(json_files),
            desc=f"{split_name}转换"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n【转换结果】")
    print(f"  成功: {success}/{len(json_files)}")
    print(f"  失败: {len(errors)}/{len(json_files)}")
    
    if errors and len(errors) <= 10:
        print(f"\n错误列表:")
        for error in errors:
            print(f"  {error}")
    
    # 统计类别分布
    ft_files = list(output_dir.glob('*.ft'))
    txt_files = list(output_dir.glob('*.txt'))
    
    class_dist = defaultdict(int)
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_dist[int(parts[0])] += 1
        except:
            pass
    
    print(f"\n【类别分布】")
    total = sum(class_dist.values())
    for cls_id in range(8):
        count = class_dist.get(cls_id, 0)
        percentage = count / total * 100 if total > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n【输出文件】")
    print(f"  .ft文件: {len(ft_files)}个")
    print(f"  .txt文件: {len(txt_files)}个")
    print(f"  输出位置: {output_dir}")
    
    return success, len(errors)


def main():
    print("=" * 80)
    print("🚀 处理所有数据集分割（train + valid）")
    print("=" * 80)
    
    base_dir = Path(r'F:\PPE1')
    
    splits = ['train', 'valid']
    
    total_success = 0
    total_errors = 0
    
    for split in splits:
        success, errors = process_split(split, base_dir)
        total_success += success
        total_errors += errors
    
    # 总结
    print("\n" + "=" * 80)
    print("📊 总体结果")
    print("=" * 80)
    print(f"  总成功: {total_success}个")
    print(f"  总失败: {total_errors}个")
    
    print(f"\n✅ 所有数据集分割处理完成！")
    print(f"\n生成的目录:")
    print(f"  Train: F:\\PPE1\\calibration_dataset\\train\\labels_mixed")
    print(f"  Valid: F:\\PPE1\\calibration_dataset\\valid\\labels_mixed")
    
    print(f"\n下一步:")
    print(f"  1. 上传到远程服务器")
    print(f"     scp -r F:\\PPE1\\calibration_dataset\\train\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/train/labels/")
    print(f"     scp -r F:\\PPE1\\calibration_dataset\\valid\\labels_mixed\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
    print(f"  2. 验证类别分布")
    print(f"  3. 开始训练")
    
    print("=" * 80)


if __name__ == '__main__':
    main()

