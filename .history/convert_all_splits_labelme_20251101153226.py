#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
转换所有数据集分割的LabelMe JSON (train/valid/test)
"""

import json
import cv2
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

LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']


def read_labelme_json(json_path):
    """读取单个LabelMe JSON文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    result = {
        'file_name': data.get('imagePath', json_path.stem + '.jpg'),
        'width': data.get('imageWidth', 0),
        'height': data.get('imageHeight', 0),
        'bbox': [],
        'hull': [],
        'categories': []
    }
    
    if 'shapes' not in data:
        return result
    
    for shape in data['shapes']:
        label = shape.get('label', '').strip()
        
        if label in LABELS_TO_REMOVE:
            continue
        
        if label not in LABEL_MAPPING:
            continue
        
        class_id = LABEL_MAPPING[label]
        points = shape.get('points', [])
        
        if len(points) < 2:
            continue
        
        points_np = np.array(points, dtype=np.float32)
        
        xs = points_np[:, 0]
        ys = points_np[:, 1]
        xmin, xmax = np.min(xs), np.max(xs)
        ymin, ymax = np.min(ys), np.max(ys)
        
        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin
        
        result['bbox'].append(np.array([x_center, y_center, width, height], dtype=np.float32))
        
        hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
        hull = hull.reshape(-1, 2)
        result['hull'].append(hull)
        
        result['categories'].append(class_id)
    
    return result


def save_labels_single(args):
    """保存单个文件的标签"""
    json_path, image_dir, save_path, normalize, terms = args
    
    try:
        data = read_labelme_json(json_path)
        
        if len(data['bbox']) == 0:
            return None
        
        image_path = image_dir / data['file_name']
        if not image_path.exists():
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                image_path = image_dir / (json_path.stem + ext)
                if image_path.exists():
                    break
        
        if not image_path.exists():
            return f"图像不存在: {data['file_name']}"
        
        w, h = data['width'], data['height']
        
        if w == 0 or h == 0:
            img = cv2.imread(str(image_path))
            if img is None:
                return f"无法读取图像: {image_path}"
            h, w = img.shape[:2]
        
        txt_labels = []
        ft_labels = []
        
        for bbox, hull, cls_ in zip(data['bbox'], data['hull'], data['categories']):
            if normalize:
                bbox_norm = (bbox / np.array([w, h, w, h])).astype(np.float32)
                hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            else:
                bbox_norm = bbox
                hull_norm = hull.reshape(-1)
            
            if terms > 0:
                hull_ft = np.array(compute_coefficients_interp(
                    hull_norm, terms=terms, return_list=True
                )).astype(np.float32)
            else:
                hull_ft = hull_norm
            
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(cls_)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(cls_)} {" ".join(hull_str)}')
        
        txt_path = save_path / (json_path.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        if terms > 0:
            ft_path = save_path / (json_path.stem + '.ft')
            with open(ft_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ft_labels))
        
        return None
        
    except Exception as e:
        return f"{json_path.name}: {e}"


def process_split(split_name, json_dir, image_dir, save_dir, terms=4):
    """处理单个数据集分割"""
    print(f"\n{'='*80}")
    print(f"🔄 处理 {split_name} 数据集")
    print(f"{'='*80}")
    
    if not json_dir.exists():
        print(f"⚠️  JSON目录不存在: {json_dir}")
        return 0, 0
    
    if not image_dir.exists():
        print(f"⚠️  图像目录不存在: {image_dir}")
        return 0, 0
    
    json_files = list(json_dir.glob("*.json"))
    print(f"\nJSON文件数: {len(json_files)}")
    
    if len(json_files) == 0:
        return 0, 0
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"开始转换...")
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                save_labels_single,
                zip(json_files, repeat(image_dir), repeat(save_dir), repeat(True), repeat(terms))
            ),
            total=len(json_files),
            desc=f"{split_name}转换"
        ))
    
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n✅ {split_name}转换完成:")
    print(f"   成功: {success}/{len(json_files)}")
    if errors:
        print(f"   失败: {len(errors)}")
        for error in errors[:5]:
            print(f"     - {error}")
    
    return success, len(json_files)


def main():
    print("="*80)
    print("🔄 LabelMe → YOLO+FT 转换（所有数据集分割）")
    print("="*80)
    
    # PPE数据集路径配置
    ppe_root = Path("F:/PPE1/calibration_dataset")
    
    # 数据集分割配置 (根据实际目录结构)
    # 注意：valid可能写作valid或val
    splits_config = [
        {
            'name': 'train',
            'json_dir': ppe_root / 'train' / 'labels',
            'image_dir': ppe_root / 'train' / 'images',
            'save_dir': Path('datasets/labels_train'),
        },
        {
            'name': 'valid',
            'json_dir': ppe_root / 'valid' / 'labels',  # 尝试valid
            'image_dir': ppe_root / 'valid' / 'images',
            'save_dir': Path('datasets/labels_valid'),
        },
        {
            'name': 'test',
            'json_dir': ppe_root / 'test' / 'labels',
            'image_dir': ppe_root / 'test' / 'images',
            'save_dir': Path('datasets/labels_test'),
        },
    ]
    
    # 如果valid不存在，尝试val
    if not splits_config[1]['json_dir'].exists():
        splits_config[1]['json_dir'] = ppe_root / 'val' / 'labels'
        splits_config[1]['image_dir'] = ppe_root / 'val' / 'images'
    
    terms = 4
    
    print(f"\n配置:")
    print(f"  PPE数据集根目录: {ppe_root}")
    print(f"  FT系数项数: {terms}")
    print(f"  类别数: {len(LABEL_MAPPING)}")
    
    # 处理每个分割
    split_stats = {}
    for split_cfg in splits_config:
        success, total = process_split(
            split_cfg['name'],
            split_cfg['json_dir'],
            split_cfg['image_dir'],
            split_cfg['save_dir'],
            terms
        )
        split_stats[split_cfg['name']] = {
            'success': success,
            'total': total,
            'save_dir': split_cfg['save_dir']
        }
    
    # ===== 合并所有标签到统一目录 =====
    print(f"\n{'='*80}")
    print("📦 合并标签到统一目录")
    print(f"{'='*80}")
    
    unified_label_dir = Path("datasets/labels")
    unified_label_dir.mkdir(parents=True, exist_ok=True)
    
    import shutil
    total_copied = 0
    
    for split_name, stats in split_stats.items():
        if stats['success'] > 0:
            source_dir = stats['save_dir']
            for ext in ['*.txt', '*.ft']:
                files = list(source_dir.glob(ext))
                for file in files:
                    dest = unified_label_dir / file.name
                    shutil.copy2(file, dest)
                total_copied += len(files)
            print(f"✅ {split_name}: 复制了 {stats['success']*2} 个文件 (.txt + .ft)")
    
    print(f"\n✅ 总计复制 {total_copied} 个标签文件到 {unified_label_dir}")
    
    # ===== 创建新的图像列表文件 =====
    print(f"\n{'='*80}")
    print("📝 创建新的图像列表文件")
    print(f"{'='*80}")
    
    list_mapping = {
        'train': ('datasets/train_clean.txt', 'datasets/train_json.txt'),
        'valid': ('datasets/val_clean.txt', 'datasets/val_json.txt'),
        'test': ('datasets/test_clean.txt', 'datasets/test_json.txt'),
    }
    
    # 获取所有有标签的图像stem
    labeled_stems = set(f.stem for f in unified_label_dir.glob("*.txt"))
    
    list_stats = {}
    for split_name, (old_list, new_list) in list_mapping.items():
        old_path = Path(old_list)
        new_path = Path(new_list)
        
        if not old_path.exists():
            continue
        
        with open(old_path, 'r', encoding='utf-8') as f:
            old_paths = [line.strip() for line in f if line.strip()]
        
        new_paths = [p for p in old_paths if Path(p).stem in labeled_stems]
        
        with open(new_path, 'w', encoding='utf-8') as f:
            for p in new_paths:
                f.write(p + '\n')
        
        retention = len(new_paths) / len(old_paths) * 100 if old_paths else 0
        list_stats[split_name] = {
            'old': len(old_paths),
            'new': len(new_paths),
            'retention': retention
        }
        
        print(f"\n✅ {split_name}:")
        print(f"   {old_list}: {len(old_paths)} → {len(new_paths)} ({retention:.1f}%)")
        print(f"   保存到: {new_path}")
    
    # ===== 生成safe.yaml =====
    print(f"\n{'='*80}")
    print("📝 生成safe.yaml配置")
    print(f"{'='*80}")
    
    total_images = sum(stats['new'] for stats in list_stats.values())
    
    yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整8类（JSON标注）

# Dataset Information:
# ├── train: {list_stats.get('train', {}).get('new', 0)} images
# ├── val: {list_stats.get('valid', {}).get('new', 0)} images
# └── test: {list_stats.get('test', {}).get('new', 0)} images
# Total: {total_images} images

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_json.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_json.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_json.txt

nc: 8

ft_coef: 4
lamda: 1.2
d0: 2.2

names: [
  'Hardhat',           # 0
  'NO-Hardhat',        # 1
  'Safety Vest',       # 2
  'NO-Safety Vest',    # 3
  'Gloves',            # 4
  'NO-Gloves',         # 5
  'Goggles',           # 6
  'NO-Goggles',        # 7
]
"""
    
    yaml_path = Path("datasets/safe.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 配置已保存: {yaml_path}")
    
    # ===== 总结 =====
    print(f"\n{'='*80}")
    print("✅ 转换完成！")
    print(f"{'='*80}")
    
    print(f"""
数据集统计:
  train: {list_stats.get('train', {}).get('new', 0)} 个图像
  val: {list_stats.get('valid', {}).get('new', 0)} 个图像
  test: {list_stats.get('test', {}).get('new', 0)} 个图像
  总计: {total_images} 个图像
  
标签统计:
  .txt文件: {len(list(unified_label_dir.glob('*.txt')))}
  .ft文件: {len(list(unified_label_dir.glob('*.ft')))}
  类别数: 8

下一步:
1. 删除缓存:
   rm -f datasets/labels.cache
   rm -f F:/PPE1/calibration_dataset/*/labels.cache

2. 开始训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0
""")


if __name__ == '__main__':
    main()


# -*- coding: utf-8 -*-
"""
转换所有数据集分割的LabelMe JSON (train/valid/test)
"""

import json
import cv2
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

LABELS_TO_REMOVE = ['NO-hardhat', 'd', 'Glove']


def read_labelme_json(json_path):
    """读取单个LabelMe JSON文件"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    result = {
        'file_name': data.get('imagePath', json_path.stem + '.jpg'),
        'width': data.get('imageWidth', 0),
        'height': data.get('imageHeight', 0),
        'bbox': [],
        'hull': [],
        'categories': []
    }
    
    if 'shapes' not in data:
        return result
    
    for shape in data['shapes']:
        label = shape.get('label', '').strip()
        
        if label in LABELS_TO_REMOVE:
            continue
        
        if label not in LABEL_MAPPING:
            continue
        
        class_id = LABEL_MAPPING[label]
        points = shape.get('points', [])
        
        if len(points) < 2:
            continue
        
        points_np = np.array(points, dtype=np.float32)
        
        xs = points_np[:, 0]
        ys = points_np[:, 1]
        xmin, xmax = np.min(xs), np.max(xs)
        ymin, ymax = np.min(ys), np.max(ys)
        
        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin
        
        result['bbox'].append(np.array([x_center, y_center, width, height], dtype=np.float32))
        
        hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
        hull = hull.reshape(-1, 2)
        result['hull'].append(hull)
        
        result['categories'].append(class_id)
    
    return result


def save_labels_single(args):
    """保存单个文件的标签"""
    json_path, image_dir, save_path, normalize, terms = args
    
    try:
        data = read_labelme_json(json_path)
        
        if len(data['bbox']) == 0:
            return None
        
        image_path = image_dir / data['file_name']
        if not image_path.exists():
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                image_path = image_dir / (json_path.stem + ext)
                if image_path.exists():
                    break
        
        if not image_path.exists():
            return f"图像不存在: {data['file_name']}"
        
        w, h = data['width'], data['height']
        
        if w == 0 or h == 0:
            img = cv2.imread(str(image_path))
            if img is None:
                return f"无法读取图像: {image_path}"
            h, w = img.shape[:2]
        
        txt_labels = []
        ft_labels = []
        
        for bbox, hull, cls_ in zip(data['bbox'], data['hull'], data['categories']):
            if normalize:
                bbox_norm = (bbox / np.array([w, h, w, h])).astype(np.float32)
                hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            else:
                bbox_norm = bbox
                hull_norm = hull.reshape(-1)
            
            if terms > 0:
                hull_ft = np.array(compute_coefficients_interp(
                    hull_norm, terms=terms, return_list=True
                )).astype(np.float32)
            else:
                hull_ft = hull_norm
            
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(cls_)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(cls_)} {" ".join(hull_str)}')
        
        txt_path = save_path / (json_path.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        if terms > 0:
            ft_path = save_path / (json_path.stem + '.ft')
            with open(ft_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ft_labels))
        
        return None
        
    except Exception as e:
        return f"{json_path.name}: {e}"


def process_split(split_name, json_dir, image_dir, save_dir, terms=4):
    """处理单个数据集分割"""
    print(f"\n{'='*80}")
    print(f"🔄 处理 {split_name} 数据集")
    print(f"{'='*80}")
    
    if not json_dir.exists():
        print(f"⚠️  JSON目录不存在: {json_dir}")
        return 0, 0
    
    if not image_dir.exists():
        print(f"⚠️  图像目录不存在: {image_dir}")
        return 0, 0
    
    json_files = list(json_dir.glob("*.json"))
    print(f"\nJSON文件数: {len(json_files)}")
    
    if len(json_files) == 0:
        return 0, 0
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"开始转换...")
    
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                save_labels_single,
                zip(json_files, repeat(image_dir), repeat(save_dir), repeat(True), repeat(terms))
            ),
            total=len(json_files),
            desc=f"{split_name}转换"
        ))
    
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n✅ {split_name}转换完成:")
    print(f"   成功: {success}/{len(json_files)}")
    if errors:
        print(f"   失败: {len(errors)}")
        for error in errors[:5]:
            print(f"     - {error}")
    
    return success, len(json_files)


def main():
    print("="*80)
    print("🔄 LabelMe → YOLO+FT 转换（所有数据集分割）")
    print("="*80)
    
    # PPE数据集路径配置
    ppe_root = Path("F:/PPE1/calibration_dataset")
    
    # 数据集分割配置 (根据实际目录结构)
    # 注意：valid可能写作valid或val
    splits_config = [
        {
            'name': 'train',
            'json_dir': ppe_root / 'train' / 'labels',
            'image_dir': ppe_root / 'train' / 'images',
            'save_dir': Path('datasets/labels_train'),
        },
        {
            'name': 'valid',
            'json_dir': ppe_root / 'valid' / 'labels',  # 尝试valid
            'image_dir': ppe_root / 'valid' / 'images',
            'save_dir': Path('datasets/labels_valid'),
        },
        {
            'name': 'test',
            'json_dir': ppe_root / 'test' / 'labels',
            'image_dir': ppe_root / 'test' / 'images',
            'save_dir': Path('datasets/labels_test'),
        },
    ]
    
    # 如果valid不存在，尝试val
    if not splits_config[1]['json_dir'].exists():
        splits_config[1]['json_dir'] = ppe_root / 'val' / 'labels'
        splits_config[1]['image_dir'] = ppe_root / 'val' / 'images'
    
    terms = 4
    
    print(f"\n配置:")
    print(f"  PPE数据集根目录: {ppe_root}")
    print(f"  FT系数项数: {terms}")
    print(f"  类别数: {len(LABEL_MAPPING)}")
    
    # 处理每个分割
    split_stats = {}
    for split_cfg in splits_config:
        success, total = process_split(
            split_cfg['name'],
            split_cfg['json_dir'],
            split_cfg['image_dir'],
            split_cfg['save_dir'],
            terms
        )
        split_stats[split_cfg['name']] = {
            'success': success,
            'total': total,
            'save_dir': split_cfg['save_dir']
        }
    
    # ===== 合并所有标签到统一目录 =====
    print(f"\n{'='*80}")
    print("📦 合并标签到统一目录")
    print(f"{'='*80}")
    
    unified_label_dir = Path("datasets/labels")
    unified_label_dir.mkdir(parents=True, exist_ok=True)
    
    import shutil
    total_copied = 0
    
    for split_name, stats in split_stats.items():
        if stats['success'] > 0:
            source_dir = stats['save_dir']
            for ext in ['*.txt', '*.ft']:
                files = list(source_dir.glob(ext))
                for file in files:
                    dest = unified_label_dir / file.name
                    shutil.copy2(file, dest)
                total_copied += len(files)
            print(f"✅ {split_name}: 复制了 {stats['success']*2} 个文件 (.txt + .ft)")
    
    print(f"\n✅ 总计复制 {total_copied} 个标签文件到 {unified_label_dir}")
    
    # ===== 创建新的图像列表文件 =====
    print(f"\n{'='*80}")
    print("📝 创建新的图像列表文件")
    print(f"{'='*80}")
    
    list_mapping = {
        'train': ('datasets/train_clean.txt', 'datasets/train_json.txt'),
        'valid': ('datasets/val_clean.txt', 'datasets/val_json.txt'),
        'test': ('datasets/test_clean.txt', 'datasets/test_json.txt'),
    }
    
    # 获取所有有标签的图像stem
    labeled_stems = set(f.stem for f in unified_label_dir.glob("*.txt"))
    
    list_stats = {}
    for split_name, (old_list, new_list) in list_mapping.items():
        old_path = Path(old_list)
        new_path = Path(new_list)
        
        if not old_path.exists():
            continue
        
        with open(old_path, 'r', encoding='utf-8') as f:
            old_paths = [line.strip() for line in f if line.strip()]
        
        new_paths = [p for p in old_paths if Path(p).stem in labeled_stems]
        
        with open(new_path, 'w', encoding='utf-8') as f:
            for p in new_paths:
                f.write(p + '\n')
        
        retention = len(new_paths) / len(old_paths) * 100 if old_paths else 0
        list_stats[split_name] = {
            'old': len(old_paths),
            'new': len(new_paths),
            'retention': retention
        }
        
        print(f"\n✅ {split_name}:")
        print(f"   {old_list}: {len(old_paths)} → {len(new_paths)} ({retention:.1f}%)")
        print(f"   保存到: {new_path}")
    
    # ===== 生成safe.yaml =====
    print(f"\n{'='*80}")
    print("📝 生成safe.yaml配置")
    print(f"{'='*80}")
    
    total_images = sum(stats['new'] for stats in list_stats.values())
    
    yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整8类（JSON标注）

# Dataset Information:
# ├── train: {list_stats.get('train', {}).get('new', 0)} images
# ├── val: {list_stats.get('valid', {}).get('new', 0)} images
# └── test: {list_stats.get('test', {}).get('new', 0)} images
# Total: {total_images} images

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_json.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_json.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_json.txt

nc: 8

ft_coef: 4
lamda: 1.2
d0: 2.2

names: [
  'Hardhat',           # 0
  'NO-Hardhat',        # 1
  'Safety Vest',       # 2
  'NO-Safety Vest',    # 3
  'Gloves',            # 4
  'NO-Gloves',         # 5
  'Goggles',           # 6
  'NO-Goggles',        # 7
]
"""
    
    yaml_path = Path("datasets/safe.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 配置已保存: {yaml_path}")
    
    # ===== 总结 =====
    print(f"\n{'='*80}")
    print("✅ 转换完成！")
    print(f"{'='*80}")
    
    print(f"""
数据集统计:
  train: {list_stats.get('train', {}).get('new', 0)} 个图像
  val: {list_stats.get('valid', {}).get('new', 0)} 个图像
  test: {list_stats.get('test', {}).get('new', 0)} 个图像
  总计: {total_images} 个图像
  
标签统计:
  .txt文件: {len(list(unified_label_dir.glob('*.txt')))}
  .ft文件: {len(list(unified_label_dir.glob('*.ft')))}
  类别数: 8

下一步:
1. 删除缓存:
   rm -f datasets/labels.cache
   rm -f F:/PPE1/calibration_dataset/*/labels.cache

2. 开始训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0
""")


if __name__ == '__main__':
    main()

