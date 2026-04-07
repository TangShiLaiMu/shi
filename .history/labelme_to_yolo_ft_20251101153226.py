#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将LabelMe格式转换为YOLO+FT格式
参考 yolov5-ft-polyiou_simple/tools/fft/coco-ft.py 的转换方法
"""

import json
import cv2
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat


def compute_coefficients_interp(xy, terms=2, interp=True, return_list=False):
    """
    计算傅里叶系数（从coco-ft.py复制）
    """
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


# 类别映射（排除异常label）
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

# 要排除的异常label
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
        'hull': [],  # 凸包点
        'categories': []
    }
    
    if 'shapes' not in data:
        return result
    
    for shape in data['shapes']:
        label = shape.get('label', '').strip()
        
        # 跳过异常label
        if label in LABELS_TO_REMOVE:
            continue
        
        # 检查label是否在映射表中
        if label not in LABEL_MAPPING:
            print(f"  ⚠️  未知label: '{label}' in {json_path.name}")
            continue
        
        class_id = LABEL_MAPPING[label]
        points = shape.get('points', [])
        
        if len(points) < 2:
            continue
        
        # 转换为numpy数组
        points_np = np.array(points, dtype=np.float32)
        
        # 计算bbox (xywh, xy为中心点)
        xs = points_np[:, 0]
        ys = points_np[:, 1]
        xmin, xmax = np.min(xs), np.max(xs)
        ymin, ymax = np.min(ys), np.max(ys)
        
        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin
        
        result['bbox'].append(np.array([x_center, y_center, width, height], dtype=np.float32))
        
        # 计算凸包
        hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
        hull = hull.reshape(-1, 2)
        result['hull'].append(hull)
        
        result['categories'].append(class_id)
    
    return result


def save_labels_single(args):
    """保存单个文件的标签（.txt和.ft）"""
    json_path, image_dir, save_path, normalize, terms = args
    
    try:
        # 读取JSON
        data = read_labelme_json(json_path)
        
        if len(data['bbox']) == 0:
            return None  # 空标注
        
        # 检查图像是否存在
        image_path = image_dir / data['file_name']
        if not image_path.exists():
            # 尝试其他扩展名
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                image_path = image_dir / (json_path.stem + ext)
                if image_path.exists():
                    break
        
        if not image_path.exists():
            return f"图像不存在: {data['file_name']}"
        
        w, h = data['width'], data['height']
        
        # 如果JSON中没有尺寸信息，从图像读取
        if w == 0 or h == 0:
            img = cv2.imread(str(image_path))
            if img is None:
                return f"无法读取图像: {image_path}"
            h, w = img.shape[:2]
        
        txt_labels = []
        ft_labels = []
        
        for bbox, hull, cls_ in zip(data['bbox'], data['hull'], data['categories']):
            # 归一化bbox
            if normalize:
                bbox_norm = (bbox / np.array([w, h, w, h])).astype(np.float32)
                hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            else:
                bbox_norm = bbox
                hull_norm = hull.reshape(-1)
            
            # 生成傅里叶系数
            if terms > 0:
                hull_ft = np.array(compute_coefficients_interp(
                    hull_norm, terms=terms, return_list=True
                )).astype(np.float32)
            else:
                hull_ft = hull_norm
            
            # 格式化输出
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(cls_)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(cls_)} {" ".join(hull_str)}')
        
        # 保存.txt文件
        txt_path = save_path / (json_path.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        # 保存.ft文件
        if terms > 0:
            ft_path = save_path / (json_path.stem + '.ft')
            with open(ft_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ft_labels))
        
        return None  # 成功
        
    except Exception as e:
        return f"{json_path.name}: {e}"


def check_data_correspondence(json_dir, image_dir):
    """检查JSON和图像的对应关系"""
    print("\n" + "="*80)
    print("🔍 检查数据对应关系")
    print("="*80)
    
    json_files = list(json_dir.glob("*.json"))
    image_files = []
    for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
        image_files.extend(list(image_dir.glob(ext)))
    
    json_stems = set(f.stem for f in json_files)
    image_stems = set(f.stem for f in image_files)
    
    print(f"\nJSON文件数: {len(json_files)}")
    print(f"图像文件数: {len(image_files)}")
    
    # 检查缺失
    missing_json = image_stems - json_stems
    missing_image = json_stems - image_stems
    
    if missing_json:
        print(f"\n⚠️  有图像但缺少JSON标注: {len(missing_json)} 个")
        for stem in list(missing_json)[:5]:
            print(f"  - {stem}")
        if len(missing_json) > 5:
            print(f"  ... 还有 {len(missing_json)-5} 个")
    
    if missing_image:
        print(f"\n⚠️  有JSON但缺少图像: {len(missing_image)} 个")
        for stem in list(missing_image)[:5]:
            print(f"  - {stem}")
        if len(missing_image) > 5:
            print(f"  ... 还有 {len(missing_image)-5} 个")
    
    if not missing_json and not missing_image:
        print(f"\n✅ 所有JSON和图像完全对应")
    
    # 检查bbox正确性
    print(f"\n" + "="*80)
    print("🔍 检查bbox坐标正确性（抽查10个）")
    print("="*80)
    
    sample_json_files = list(json_files)[:10]
    
    for json_file in sample_json_files:
        try:
            data = read_labelme_json(json_file)
            
            # 找到对应图像
            image_path = None
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                temp_path = image_dir / (json_file.stem + ext)
                if temp_path.exists():
                    image_path = temp_path
                    break
            
            if not image_path:
                print(f"⚠️  {json_file.stem}: 找不到对应图像")
                continue
            
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"⚠️  {json_file.stem}: 无法读取图像")
                continue
            
            h, w = img.shape[:2]
            
            print(f"\n✅ {json_file.stem}:")
            print(f"   图像尺寸: {w}x{h}")
            print(f"   标注数量: {len(data['bbox'])}")
            
            for i, (bbox, cls_id) in enumerate(zip(data['bbox'], data['categories'])):
                x_center, y_center, width, height = bbox
                
                # 检查坐标是否在图像范围内
                if (0 <= x_center <= w and 0 <= y_center <= h and 
                    width > 0 and height > 0 and width <= w and height <= h):
                    
                    # 归一化后检查
                    x_norm = x_center / w
                    y_norm = y_center / h
                    w_norm = width / w
                    h_norm = height / h
                    
                    label_name = [k for k, v in LABEL_MAPPING.items() if v == cls_id][0]
                    
                    print(f"   目标{i+1}: class={cls_id}({label_name}), "
                          f"归一化后=[{x_norm:.3f}, {y_norm:.3f}, {w_norm:.3f}, {h_norm:.3f}] ✅")
                else:
                    print(f"   目标{i+1}: ❌ 坐标超出范围!")
                    print(f"           bbox=[{x_center:.1f}, {y_center:.1f}, {width:.1f}, {height:.1f}]")
                    print(f"           图像=[{w}, {h}]")
                    
        except Exception as e:
            print(f"❌ {json_file.stem}: {e}")


def main():
    print("="*80)
    print("🔄 LabelMe → YOLO+FT 转换")
    print("="*80)
    
    # 配置
    json_dir = Path("F:/PPE1/calibration_dataset/train/labels")
    image_dir = Path("F:/PPE1/calibration_dataset/train/images")
    save_dir = Path("datasets/labels_new")
    terms = 4  # 傅里叶系数项数，与yolov8-EdgeAware.yaml一致
    
    print(f"\n配置:")
    print(f"  JSON目录: {json_dir}")
    print(f"  图像目录: {image_dir}")
    print(f"  输出目录: {save_dir}")
    print(f"  FT系数项数: {terms}")
    print(f"  类别数 (nc): {len(LABEL_MAPPING)}")
    
    # Step 1: 检查数据对应关系
    if json_dir.exists() and image_dir.exists():
        check_data_correspondence(json_dir, image_dir)
    else:
        print(f"\n❌ 目录不存在:")
        if not json_dir.exists():
            print(f"   {json_dir}")
        if not image_dir.exists():
            print(f"   {image_dir}")
        return
    
    # Step 2: 转换标签
    print(f"\n" + "="*80)
    print("🔄 转换标签 (生成.txt和.ft)")
    print("="*80)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    json_files = list(json_dir.glob("*.json"))
    
    print(f"\n开始转换 {len(json_files)} 个文件...")
    
    # 使用多进程
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                save_labels_single,
                zip(json_files, repeat(image_dir), repeat(save_dir), repeat(True), repeat(terms))
            ),
            total=len(json_files),
            desc="转换进度"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n✅ 转换完成:")
    print(f"   成功: {success}/{len(json_files)}")
    print(f"   失败: {len(errors)}")
    
    if errors:
        print(f"\n⚠️  错误详情 (前10个):")
        for error in errors[:10]:
            print(f"   {error}")
    
    # Step 3: 生成新的safe.yaml
    print(f"\n" + "="*80)
    print("📝 生成safe.yaml")
    print("="*80)
    
    yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整{len(LABEL_MAPPING)}类

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_clean.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_clean.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_clean.txt

nc: {len(LABEL_MAPPING)}

# Fourier Transform (FT) configuration
ft_coef: {terms}
lamda: 1.2
d0: 2.2

names: [
"""
    
    for label, class_id in sorted(LABEL_MAPPING.items(), key=lambda x: x[1]):
        yaml_content += f"  '{label}',  # {class_id}\n"
    
    yaml_content += "]\n"
    
    yaml_path = Path("datasets/safe_new.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 配置文件已保存: {yaml_path}")
    
    print(f"\n" + "="*80)
    print("✅ 全部完成！")
    print("="*80)
    
    print(f"""
下一步:
1. 应用新标签:
   rm -rf datasets/labels
   mv datasets/labels_new datasets/labels

2. 应用新配置:
   cp datasets/safe_new.yaml datasets/safe.yaml

3. 删除缓存:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache

4. 重新训练:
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
将LabelMe格式转换为YOLO+FT格式
参考 yolov5-ft-polyiou_simple/tools/fft/coco-ft.py 的转换方法
"""

import json
import cv2
from pathlib import Path
from tqdm import tqdm
import numpy as np
from multiprocessing import Pool
from itertools import repeat


def compute_coefficients_interp(xy, terms=2, interp=True, return_list=False):
    """
    计算傅里叶系数（从coco-ft.py复制）
    """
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


# 类别映射（排除异常label）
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

# 要排除的异常label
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
        'hull': [],  # 凸包点
        'categories': []
    }
    
    if 'shapes' not in data:
        return result
    
    for shape in data['shapes']:
        label = shape.get('label', '').strip()
        
        # 跳过异常label
        if label in LABELS_TO_REMOVE:
            continue
        
        # 检查label是否在映射表中
        if label not in LABEL_MAPPING:
            print(f"  ⚠️  未知label: '{label}' in {json_path.name}")
            continue
        
        class_id = LABEL_MAPPING[label]
        points = shape.get('points', [])
        
        if len(points) < 2:
            continue
        
        # 转换为numpy数组
        points_np = np.array(points, dtype=np.float32)
        
        # 计算bbox (xywh, xy为中心点)
        xs = points_np[:, 0]
        ys = points_np[:, 1]
        xmin, xmax = np.min(xs), np.max(xs)
        ymin, ymax = np.min(ys), np.max(ys)
        
        x_center = (xmin + xmax) / 2
        y_center = (ymin + ymax) / 2
        width = xmax - xmin
        height = ymax - ymin
        
        result['bbox'].append(np.array([x_center, y_center, width, height], dtype=np.float32))
        
        # 计算凸包
        hull = cv2.convexHull(points_np.reshape(-1, 1, 2))
        hull = hull.reshape(-1, 2)
        result['hull'].append(hull)
        
        result['categories'].append(class_id)
    
    return result


def save_labels_single(args):
    """保存单个文件的标签（.txt和.ft）"""
    json_path, image_dir, save_path, normalize, terms = args
    
    try:
        # 读取JSON
        data = read_labelme_json(json_path)
        
        if len(data['bbox']) == 0:
            return None  # 空标注
        
        # 检查图像是否存在
        image_path = image_dir / data['file_name']
        if not image_path.exists():
            # 尝试其他扩展名
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                image_path = image_dir / (json_path.stem + ext)
                if image_path.exists():
                    break
        
        if not image_path.exists():
            return f"图像不存在: {data['file_name']}"
        
        w, h = data['width'], data['height']
        
        # 如果JSON中没有尺寸信息，从图像读取
        if w == 0 or h == 0:
            img = cv2.imread(str(image_path))
            if img is None:
                return f"无法读取图像: {image_path}"
            h, w = img.shape[:2]
        
        txt_labels = []
        ft_labels = []
        
        for bbox, hull, cls_ in zip(data['bbox'], data['hull'], data['categories']):
            # 归一化bbox
            if normalize:
                bbox_norm = (bbox / np.array([w, h, w, h])).astype(np.float32)
                hull_norm = (hull / np.array([w, h])).astype(np.float32).reshape(-1)
            else:
                bbox_norm = bbox
                hull_norm = hull.reshape(-1)
            
            # 生成傅里叶系数
            if terms > 0:
                hull_ft = np.array(compute_coefficients_interp(
                    hull_norm, terms=terms, return_list=True
                )).astype(np.float32)
            else:
                hull_ft = hull_norm
            
            # 格式化输出
            bbox_str = [f'{x:.6f}' for x in bbox_norm]
            hull_str = [f'{x:.8f}' for x in hull_ft]
            
            txt_labels.append(f'{int(cls_)} {" ".join(bbox_str)}')
            ft_labels.append(f'{int(cls_)} {" ".join(hull_str)}')
        
        # 保存.txt文件
        txt_path = save_path / (json_path.stem + '.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write('\n'.join(txt_labels))
        
        # 保存.ft文件
        if terms > 0:
            ft_path = save_path / (json_path.stem + '.ft')
            with open(ft_path, 'w', encoding='utf-8') as f:
                f.write('\n'.join(ft_labels))
        
        return None  # 成功
        
    except Exception as e:
        return f"{json_path.name}: {e}"


def check_data_correspondence(json_dir, image_dir):
    """检查JSON和图像的对应关系"""
    print("\n" + "="*80)
    print("🔍 检查数据对应关系")
    print("="*80)
    
    json_files = list(json_dir.glob("*.json"))
    image_files = []
    for ext in ['*.jpg', '*.JPG', '*.png', '*.PNG']:
        image_files.extend(list(image_dir.glob(ext)))
    
    json_stems = set(f.stem for f in json_files)
    image_stems = set(f.stem for f in image_files)
    
    print(f"\nJSON文件数: {len(json_files)}")
    print(f"图像文件数: {len(image_files)}")
    
    # 检查缺失
    missing_json = image_stems - json_stems
    missing_image = json_stems - image_stems
    
    if missing_json:
        print(f"\n⚠️  有图像但缺少JSON标注: {len(missing_json)} 个")
        for stem in list(missing_json)[:5]:
            print(f"  - {stem}")
        if len(missing_json) > 5:
            print(f"  ... 还有 {len(missing_json)-5} 个")
    
    if missing_image:
        print(f"\n⚠️  有JSON但缺少图像: {len(missing_image)} 个")
        for stem in list(missing_image)[:5]:
            print(f"  - {stem}")
        if len(missing_image) > 5:
            print(f"  ... 还有 {len(missing_image)-5} 个")
    
    if not missing_json and not missing_image:
        print(f"\n✅ 所有JSON和图像完全对应")
    
    # 检查bbox正确性
    print(f"\n" + "="*80)
    print("🔍 检查bbox坐标正确性（抽查10个）")
    print("="*80)
    
    sample_json_files = list(json_files)[:10]
    
    for json_file in sample_json_files:
        try:
            data = read_labelme_json(json_file)
            
            # 找到对应图像
            image_path = None
            for ext in ['.jpg', '.JPG', '.png', '.PNG']:
                temp_path = image_dir / (json_file.stem + ext)
                if temp_path.exists():
                    image_path = temp_path
                    break
            
            if not image_path:
                print(f"⚠️  {json_file.stem}: 找不到对应图像")
                continue
            
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"⚠️  {json_file.stem}: 无法读取图像")
                continue
            
            h, w = img.shape[:2]
            
            print(f"\n✅ {json_file.stem}:")
            print(f"   图像尺寸: {w}x{h}")
            print(f"   标注数量: {len(data['bbox'])}")
            
            for i, (bbox, cls_id) in enumerate(zip(data['bbox'], data['categories'])):
                x_center, y_center, width, height = bbox
                
                # 检查坐标是否在图像范围内
                if (0 <= x_center <= w and 0 <= y_center <= h and 
                    width > 0 and height > 0 and width <= w and height <= h):
                    
                    # 归一化后检查
                    x_norm = x_center / w
                    y_norm = y_center / h
                    w_norm = width / w
                    h_norm = height / h
                    
                    label_name = [k for k, v in LABEL_MAPPING.items() if v == cls_id][0]
                    
                    print(f"   目标{i+1}: class={cls_id}({label_name}), "
                          f"归一化后=[{x_norm:.3f}, {y_norm:.3f}, {w_norm:.3f}, {h_norm:.3f}] ✅")
                else:
                    print(f"   目标{i+1}: ❌ 坐标超出范围!")
                    print(f"           bbox=[{x_center:.1f}, {y_center:.1f}, {width:.1f}, {height:.1f}]")
                    print(f"           图像=[{w}, {h}]")
                    
        except Exception as e:
            print(f"❌ {json_file.stem}: {e}")


def main():
    print("="*80)
    print("🔄 LabelMe → YOLO+FT 转换")
    print("="*80)
    
    # 配置
    json_dir = Path("F:/PPE1/calibration_dataset/train/labels")
    image_dir = Path("F:/PPE1/calibration_dataset/train/images")
    save_dir = Path("datasets/labels_new")
    terms = 4  # 傅里叶系数项数，与yolov8-EdgeAware.yaml一致
    
    print(f"\n配置:")
    print(f"  JSON目录: {json_dir}")
    print(f"  图像目录: {image_dir}")
    print(f"  输出目录: {save_dir}")
    print(f"  FT系数项数: {terms}")
    print(f"  类别数 (nc): {len(LABEL_MAPPING)}")
    
    # Step 1: 检查数据对应关系
    if json_dir.exists() and image_dir.exists():
        check_data_correspondence(json_dir, image_dir)
    else:
        print(f"\n❌ 目录不存在:")
        if not json_dir.exists():
            print(f"   {json_dir}")
        if not image_dir.exists():
            print(f"   {image_dir}")
        return
    
    # Step 2: 转换标签
    print(f"\n" + "="*80)
    print("🔄 转换标签 (生成.txt和.ft)")
    print("="*80)
    
    save_dir.mkdir(parents=True, exist_ok=True)
    
    json_files = list(json_dir.glob("*.json"))
    
    print(f"\n开始转换 {len(json_files)} 个文件...")
    
    # 使用多进程
    with Pool(8) as pool:
        results = list(tqdm(
            pool.imap(
                save_labels_single,
                zip(json_files, repeat(image_dir), repeat(save_dir), repeat(True), repeat(terms))
            ),
            total=len(json_files),
            desc="转换进度"
        ))
    
    # 统计结果
    errors = [r for r in results if r is not None]
    success = len(json_files) - len(errors)
    
    print(f"\n✅ 转换完成:")
    print(f"   成功: {success}/{len(json_files)}")
    print(f"   失败: {len(errors)}")
    
    if errors:
        print(f"\n⚠️  错误详情 (前10个):")
        for error in errors[:10]:
            print(f"   {error}")
    
    # Step 3: 生成新的safe.yaml
    print(f"\n" + "="*80)
    print("📝 生成safe.yaml")
    print("="*80)
    
    yaml_content = f"""# Ultralytics YOLO 🚀, AGPL-3.0 license
# PPE Dataset - 完整{len(LABEL_MAPPING)}类

train: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\train_clean.txt
val: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\val_clean.txt
test: C:\\Users\\Administrator\\Desktop\\ultralytics-main\\datasets\\test_clean.txt

nc: {len(LABEL_MAPPING)}

# Fourier Transform (FT) configuration
ft_coef: {terms}
lamda: 1.2
d0: 2.2

names: [
"""
    
    for label, class_id in sorted(LABEL_MAPPING.items(), key=lambda x: x[1]):
        yaml_content += f"  '{label}',  # {class_id}\n"
    
    yaml_content += "]\n"
    
    yaml_path = Path("datasets/safe_new.yaml")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    
    print(f"✅ 配置文件已保存: {yaml_path}")
    
    print(f"\n" + "="*80)
    print("✅ 全部完成！")
    print("="*80)
    
    print(f"""
下一步:
1. 应用新标签:
   rm -rf datasets/labels
   mv datasets/labels_new datasets/labels

2. 应用新配置:
   cp datasets/safe_new.yaml datasets/safe.yaml

3. 删除缓存:
   rm -f F:/PPE1/calibration_dataset/train/labels.cache
   rm -f datasets/labels.cache

4. 重新训练:
   yolo detect train \\
     data=datasets/safe.yaml \\
     model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
     batch=4 \\
     epochs=100 \\
     device=0
""")


if __name__ == '__main__':
    main()

