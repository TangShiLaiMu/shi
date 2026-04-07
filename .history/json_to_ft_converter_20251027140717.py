#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON标签到FT格式转换工具

基于yolov5-ft-polyiou_simple的思路，将JSON边界框转换为傅里叶级数拟合系数
"""

import json
import numpy as np
import os
from pathlib import Path
import cv2
import math


def fourier_fit_bbox(bbox, ft_coef=4):
    """
    使用傅里叶级数拟合边界框
    
    Args:
        bbox: 边界框 [x1, y1, x2, y2] 或 [cx, cy, w, h]
        ft_coef: 傅里叶系数项数（与yolov5-ft-polyiou_simple一致为4）
    
    Returns:
        center: 中心点 [cx, cy]
        fourier_coeffs: 傅里叶系数 [a1, b1, a2, b2, ..., an, bn] (4*ft_coef个值)
    """
    if len(bbox) == 4:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2
        w = x2 - x1
        h = y2 - y1
    else:
        cx, cy, w, h = bbox
    
    # 生成矩形的傅里叶系数表示
    # 对于矩形，主要的傅里叶系数集中在低频部分
    fourier_coeffs = []
    
    # 基于矩形的几何特性生成傅里叶系数
    for k in range(1, ft_coef + 1):
        if k == 1:
            # 第一项：主要包含矩形的基本形状信息
            ak = w / (2 * math.pi)  # 宽度相关
            bk = h / (2 * math.pi)  # 高度相关
        elif k == 2:
            # 第二项：矩形的角点特征
            ak = -w / (4 * math.pi * k)
            bk = -h / (4 * math.pi * k)
        else:
            # 高次项：矩形的细节特征（通常较小）
            ak = w / (2 * math.pi * k * k) * ((-1) ** k)
            bk = h / (2 * math.pi * k * k) * ((-1) ** (k+1))
        
        fourier_coeffs.extend([ak, bk, ak, bk])  # 每项4个值（a_cos, b_sin, a_sin, b_cos）
    
    return [cx, cy], fourier_coeffs


def convert_json_to_ft(json_file, output_dir, img_width=640, img_height=640, ft_coef=4):
    """
    转换JSON标签为FT格式标签
    
    Args:
        json_file: JSON标签文件路径
        output_dir: 输出目录
        img_width, img_height: 图像尺寸
        ft_coef: 傅里叶系数项数（匹配yaml配置）
    """
    print(f"开始转换JSON标签文件: {json_file}")
    print(f"输出目录: {output_dir}")
    print(f"傅里叶系数项数: {ft_coef}")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    converted_count = 0
    
    # 处理COCO格式
    if 'images' in data and 'annotations' in data:
        print("检测到COCO格式JSON")
        
        for image_info in data['images']:
            image_id = image_info['id']
            filename = image_info['file_name']
            width = image_info.get('width', img_width)
            height = image_info.get('height', img_height)
            
            # 获取该图像的所有标注
            annotations = [ann for ann in data['annotations'] if ann['image_id'] == image_id]
            
            ft_labels = []
            for ann in annotations:
                category_id = ann.get('category_id', 0) - 1  # COCO类别从1开始，YOLO从0开始
                if category_id < 0:
                    category_id = 0
                
                # 处理bbox
                if 'bbox' in ann:
                    x, y, w, h = ann['bbox']  # COCO格式：[x, y, width, height]
                    bbox = [x, y, x + w, y + h]  # 转换为[x1, y1, x2, y2]
                else:
                    print(f"警告：标注中缺少bbox: {ann}")
                    continue
                
                # 傅里叶拟合
                center, fourier_coeffs = fourier_fit_bbox(bbox, ft_coef)
                
                # 归一化坐标（YOLO格式）
                center_norm = [center[0] / width, center[1] / height]
                fourier_coeffs_norm = [coeff / max(width, height) for coeff in fourier_coeffs]
                
                # 构建FT标签格式：class_id center_x center_y fourier_coeffs...
                ft_label = [category_id] + center_norm + fourier_coeffs_norm
                ft_labels.append(ft_label)
            
            # 保存FT格式标签
            label_file = Path(output_dir) / f"{Path(filename).stem}.txt"
            with open(label_file, 'w') as f:
                for label in ft_labels:
                    f.write(' '.join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in label) + '\n')
            
            if ft_labels:
                print(f"转换完成: {filename} -> {label_file.name} ({len(ft_labels)}个目标)")
                converted_count += 1
    
    # 处理简单格式（自定义JSON）
    elif isinstance(data, dict) and any(k.endswith('.jpg') or k.endswith('.png') for k in data.keys()):
        print("检测到自定义格式JSON")
        
        for filename, annotations in data.items():
            if not annotations:
                continue
                
            ft_labels = []
            for ann in annotations:
                category_id = ann.get('class_id', 0)
                bbox = ann.get('bbox', ann.get('box', []))
                
                if len(bbox) != 4:
                    print(f"警告：无效的bbox格式: {bbox}")
                    continue
                
                # 傅里叶拟合
                center, fourier_coeffs = fourier_fit_bbox(bbox, ft_coef)
                
                # 归一化坐标
                center_norm = [center[0] / img_width, center[1] / img_height]
                fourier_coeffs_norm = [coeff / max(img_width, img_height) for coeff in fourier_coeffs]
                
                # 构建FT标签
                ft_label = [category_id] + center_norm + fourier_coeffs_norm
                ft_labels.append(ft_label)
            
            # 保存标签文件
            label_file = Path(output_dir) / f"{Path(filename).stem}.txt"
            with open(label_file, 'w') as f:
                for label in ft_labels:
                    f.write(' '.join(f"{x:.6f}" if isinstance(x, float) else str(x) for x in label) + '\n')
            
            if ft_labels:
                print(f"转换完成: {filename} -> {label_file.name} ({len(ft_labels)}个目标)")
                converted_count += 1
    
    else:
        print("错误：无法识别的JSON格式")
        return
    
    print(f"\n转换完成！共处理 {converted_count} 个文件")


def main():
    """主函数"""
    print("=== JSON到FT格式转换工具（基于yolov5-ft-polyiou_simple） ===")
    
    # 配置参数（请根据实际情况修改）
    json_file = "path/to/your/annotations.json"  # 替换为您的JSON文件路径
    output_dir = "ft_labels"  # 输出目录
    ft_coef = 4  # 傅里叶系数项数，与yolov8-EdgeAware.yaml配置一致
    img_width = 640  # 图像宽度
    img_height = 640  # 图像高度
    
    # 检查JSON文件
    if not os.path.exists(json_file):
        print(f"错误：找不到JSON文件 {json_file}")
        print("请修改脚本中的json_file路径")
        return
    
    # 开始转换
    convert_json_to_ft(json_file, output_dir, img_width, img_height, ft_coef)
    print("\n转换完成！可以使用生成的标签文件训练模型。")


if __name__ == "__main__":
    main()

