#!/usr/bin/env python3
"""
从F:\PPE1\calibration_dataset\valid\labels中的JSON直接生成.txt和.ft文件
类别映射来自JSON的label字段
"""

import json
import cv2
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat
from collections import defaultdict


# 类别映射
LABEL_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

# 要移除的标签
LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']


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
    """处理单个JSON文件，直接生成.txt和.ft文件"""
    json_file, image_dir, output_dir, terms = args
    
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
        
        txt_labels = []
        ft_labels = []
        
        for shape in shapes:
            label = shape.get('label', '').strip()
            
            # 过滤无效标签
            if label in LABELS_TO_REMOVE:
                continue
            
            if label not in LABEL_MAPPING:
                continue
            
            class_id = LABEL_MAPPING[label]
            points = shape.get('points', [])
            
            if len(points) < 3:
                continue
            
            # 转换为numpy数组
            points_np = np.array(points, dtype=np.float32)
            
            # 计算bbox (min-max包围盒)
            xs = points_np[:, 0]
            ys = points_np[:, 1]
            xmin, xmax = np.min(xs), np.max(xs)
            ymin, ymax = np.min(ys), np.max(ys)
            
            x_center = (xmin + xmax) / 2
            y_center = (ymin + ymax) / 2
            width = xmax - xmin
            height = ymax - ymin
            
            # 归一化bbox
            bbox_norm = np.array([x_center, y_center, width, height], dtype=np.float32)
            bbox_norm = bbox_norm / np.array([w, h, w, h])
            
            # 计算凸包用于Fourier系数
            hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
            hull = hull.reshape(-1, 2)
            
            # 归一化hull
            hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            
            # 计算Fourier系数
            hull_ft = np.array(compute_coefficients_interp(
                hull_norm, terms=terms, return_list=True
            )).astype(np.float32)
            
            # 格式化输出
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(class_id)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(class_id)} {" ".join(hull_str)}')
        
        if not txt_labels:
            return f"⚠️  {json_file.name}: 没有有效标注"
        
        # 保存.txt文件
        txt_path = output_dir / (json_file.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        # 保存.ft文件
        ft_path = output_dir / (json_file.stem + '.ft')
        with open(ft_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ft_labels))
        
        return None  # 成功
        
    except Exception as e:
        return f"❌ {json_file.name}: {e}"


def main():
    print("=" * 80)
    print("🔄 从JSON直接生成VALID数据集标注")
    print("=" * 80)
    
    # 路径配置
    json_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')
    image_dir = Path(r'F:\PPE1\calibration_dataset\valid\images')
    output_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
    
    print(f"\n【配置】")
    print(f"  JSON目录: {json_dir}")
    print(f"  图片目录: {image_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  类别映射: {LABEL_MAPPING}")
    
    # 检查目录
    if not json_dir.exists():
        print(f"\n❌ JSON目录不存在: {json_dir}")
        return
    
    # 获取JSON文件
    json_files = list(json_dir.glob('*.json'))
    print(f"\n找到 {len(json_files)} 个JSON文件")
    
    if len(json_files) == 0:
        print("❌ 没有JSON文件！")
        return
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 多进程处理
    print(f"\n开始处理...")
    terms = 4
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                process_single_json,
                zip(json_files, repeat(image_dir), repeat(output_dir), repeat(terms))
            ),
            total=len(json_files),
            desc="valid转换"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n" + "=" * 80)
    print(f"📊 转换结果")
    print("=" * 80)
    print(f"  成功: {success}/{len(json_files)}")
    print(f"  失败: {len(errors)}/{len(json_files)}")
    
    if errors and len(errors) <= 10:
        print(f"\n错误列表:")
        for error in errors:
            print(f"  {error}")
    
    # 统计类别分布
    ft_files = list(output_dir.glob('*.ft'))
    txt_files = list(output_dir.glob('*.txt'))
    
    txt_class_dist = defaultdict(int)
    ft_class_dist = defaultdict(int)
    
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        txt_class_dist[int(parts[0])] += 1
        except:
            pass
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_class_dist[int(parts[0])] += 1
        except:
            pass
    
    print(f"\n" + "=" * 80)
    print(f"📊 类别分布")
    print("=" * 80)
    
    print(f"\n【.txt文件类别分布】")
    total_txt = sum(txt_class_dist.values())
    for cls_id in range(8):
        count = txt_class_dist.get(cls_id, 0)
        percentage = count / total_txt * 100 if total_txt > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n【.ft文件类别分布】")
    total_ft = sum(ft_class_dist.values())
    for cls_id in range(8):
        count = ft_class_dist.get(cls_id, 0)
        percentage = count / total_ft * 100 if total_ft > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n【输出文件】")
    print(f"  .ft文件: {len(ft_files)}个")
    print(f"  .txt文件: {len(txt_files)}个")
    print(f"  输出位置: {output_dir}")
    
    # 验证一致性
    if txt_class_dist == ft_class_dist:
        print(f"\n✅ .txt和.ft类别分布完全一致！")
    else:
        print(f"\n⚠️  .txt和.ft类别分布不一致")
    
    print(f"\n" + "=" * 80)
    print("✅ VALID数据集处理完成！")
    print("=" * 80)
    
    print(f"\n下一步:")
    print(f"  1. 上传到远程服务器:")
    print(f"     scp -r {output_dir}\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
    print(f"  2. 验证类别分布")
    print(f"  3. 开始训练")
    
    print("=" * 80)


if __name__ == '__main__':
    main()


"""
从F:\PPE1\calibration_dataset\valid\labels中的JSON直接生成.txt和.ft文件
类别映射来自JSON的label字段
"""

import json
import cv2
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat
from collections import defaultdict


# 类别映射
LABEL_MAPPING = {
    'Hardhat': 0,
    'NO-Hardhat': 1,
    'Safety Vest': 2,
    'NO-Safety Vest': 3,
    'Gloves': 4,
    'NO-Gloves': 5,
    'Goggles': 6,
    'NO-Goggles': 7,
}

# 要移除的标签
LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']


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
    """处理单个JSON文件，直接生成.txt和.ft文件"""
    json_file, image_dir, output_dir, terms = args
    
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
        
        txt_labels = []
        ft_labels = []
        
        for shape in shapes:
            label = shape.get('label', '').strip()
            
            # 过滤无效标签
            if label in LABELS_TO_REMOVE:
                continue
            
            if label not in LABEL_MAPPING:
                continue
            
            class_id = LABEL_MAPPING[label]
            points = shape.get('points', [])
            
            if len(points) < 3:
                continue
            
            # 转换为numpy数组
            points_np = np.array(points, dtype=np.float32)
            
            # 计算bbox (min-max包围盒)
            xs = points_np[:, 0]
            ys = points_np[:, 1]
            xmin, xmax = np.min(xs), np.max(xs)
            ymin, ymax = np.min(ys), np.max(ys)
            
            x_center = (xmin + xmax) / 2
            y_center = (ymin + ymax) / 2
            width = xmax - xmin
            height = ymax - ymin
            
            # 归一化bbox
            bbox_norm = np.array([x_center, y_center, width, height], dtype=np.float32)
            bbox_norm = bbox_norm / np.array([w, h, w, h])
            
            # 计算凸包用于Fourier系数
            hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
            hull = hull.reshape(-1, 2)
            
            # 归一化hull
            hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            
            # 计算Fourier系数
            hull_ft = np.array(compute_coefficients_interp(
                hull_norm, terms=terms, return_list=True
            )).astype(np.float32)
            
            # 格式化输出
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(class_id)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(class_id)} {" ".join(hull_str)}')
        
        if not txt_labels:
            return f"⚠️  {json_file.name}: 没有有效标注"
        
        # 保存.txt文件
        txt_path = output_dir / (json_file.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        # 保存.ft文件
        ft_path = output_dir / (json_file.stem + '.ft')
        with open(ft_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(ft_labels))
        
        return None  # 成功
        
    except Exception as e:
        return f"❌ {json_file.name}: {e}"


def main():
    print("=" * 80)
    print("🔄 从JSON直接生成VALID数据集标注")
    print("=" * 80)
    
    # 路径配置
    json_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels')
    image_dir = Path(r'F:\PPE1\calibration_dataset\valid\images')
    output_dir = Path(r'F:\PPE1\calibration_dataset\valid\labels_mixed')
    
    print(f"\n【配置】")
    print(f"  JSON目录: {json_dir}")
    print(f"  图片目录: {image_dir}")
    print(f"  输出目录: {output_dir}")
    print(f"  类别映射: {LABEL_MAPPING}")
    
    # 检查目录
    if not json_dir.exists():
        print(f"\n❌ JSON目录不存在: {json_dir}")
        return
    
    # 获取JSON文件
    json_files = list(json_dir.glob('*.json'))
    print(f"\n找到 {len(json_files)} 个JSON文件")
    
    if len(json_files) == 0:
        print("❌ 没有JSON文件！")
        return
    
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 多进程处理
    print(f"\n开始处理...")
    terms = 4
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                process_single_json,
                zip(json_files, repeat(image_dir), repeat(output_dir), repeat(terms))
            ),
            total=len(json_files),
            desc="valid转换"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n" + "=" * 80)
    print(f"📊 转换结果")
    print("=" * 80)
    print(f"  成功: {success}/{len(json_files)}")
    print(f"  失败: {len(errors)}/{len(json_files)}")
    
    if errors and len(errors) <= 10:
        print(f"\n错误列表:")
        for error in errors:
            print(f"  {error}")
    
    # 统计类别分布
    ft_files = list(output_dir.glob('*.ft'))
    txt_files = list(output_dir.glob('*.txt'))
    
    txt_class_dist = defaultdict(int)
    ft_class_dist = defaultdict(int)
    
    for txt_file in txt_files:
        try:
            with open(txt_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        txt_class_dist[int(parts[0])] += 1
        except:
            pass
    
    for ft_file in ft_files:
        try:
            with open(ft_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 3:
                        ft_class_dist[int(parts[0])] += 1
        except:
            pass
    
    print(f"\n" + "=" * 80)
    print(f"📊 类别分布")
    print("=" * 80)
    
    print(f"\n【.txt文件类别分布】")
    total_txt = sum(txt_class_dist.values())
    for cls_id in range(8):
        count = txt_class_dist.get(cls_id, 0)
        percentage = count / total_txt * 100 if total_txt > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n【.ft文件类别分布】")
    total_ft = sum(ft_class_dist.values())
    for cls_id in range(8):
        count = ft_class_dist.get(cls_id, 0)
        percentage = count / total_ft * 100 if total_ft > 0 else 0
        print(f"  类别{cls_id}: {count:5d}个 ({percentage:5.1f}%)")
    
    print(f"\n【输出文件】")
    print(f"  .ft文件: {len(ft_files)}个")
    print(f"  .txt文件: {len(txt_files)}个")
    print(f"  输出位置: {output_dir}")
    
    # 验证一致性
    if txt_class_dist == ft_class_dist:
        print(f"\n✅ .txt和.ft类别分布完全一致！")
    else:
        print(f"\n⚠️  .txt和.ft类别分布不一致")
    
    print(f"\n" + "=" * 80)
    print("✅ VALID数据集处理完成！")
    print("=" * 80)
    
    print(f"\n下一步:")
    print(f"  1. 上传到远程服务器:")
    print(f"     scp -r {output_dir}\\* root@server:/root/autodl-tmp/calibration_dataset/valid/labels/")
    print(f"  2. 验证类别分布")
    print(f"  3. 开始训练")
    
    print("=" * 80)


if __name__ == '__main__':
    main()

