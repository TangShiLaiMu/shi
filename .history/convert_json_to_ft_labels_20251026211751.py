#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON旋转边界框数据转换脚本
将JSON格式的旋转边界框数据转换为YOLO-FT训练格式

支持的输入格式：
1. COCO格式的JSON文件（包含旋转边界框）
2. 自定义JSON格式

输出格式：
- YOLO格式的txt标签文件
- 傅里叶变换系数格式
"""

import json
import numpy as np
import cv2
import os
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional
import argparse

def rotated_box_to_fourier_coef(rotated_box, ft_coef=4):
    """
    将旋转边界框转换为傅里叶系数
    
    Args:
        rotated_box: 旋转边界框，格式可以是：
            - [cx, cy, w, h, angle] (中心坐标，宽高，角度)
            - [x1, y1, x2, y2, x3, y3, x4, y4] (四个角点坐标)
        ft_coef: 傅里叶系数组数
    
    Returns:
        list: [cx, cy, coef1_1, coef1_2, coef1_3, coef1_4, ...]
    """
    
    if len(rotated_box) == 5:
        # 格式: [cx, cy, w, h, angle]
        cx, cy, w, h, angle = rotated_box
        
        # 将角度转换为弧度
        angle_rad = math.radians(angle)
        
        # 计算四个角点
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)
        
        # 相对于中心的角点偏移
        dx = w / 2
        dy = h / 2
        
        # 四个角点（相对于中心）
        corners = [
            (-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)
        ]
        
        # 旋转并转换到绝对坐标
        rotated_corners = []
        for x, y in corners:
            rx = cx + x * cos_a - y * sin_a
            ry = cy + x * sin_a + y * cos_a
            rotated_corners.extend([rx, ry])
            
    elif len(rotated_box) == 8:
        # 格式: [x1, y1, x2, y2, x3, y3, x4, y4]
        points = np.array(rotated_box).reshape(4, 2)
        cx = np.mean(points[:, 0])
        cy = np.mean(points[:, 1])
        rotated_corners = rotated_box
    else:
        raise ValueError(f"不支持的边界框格式，长度为{len(rotated_box)}")
    
    # 计算傅里叶系数
    # 这里使用简化的傅里叶变换方法
    # 实际实现可能需要更复杂的算法
    
    coefficients = [cx, cy]  # 中心坐标
    
    # 生成傅里叶系数（简化版本）
    for i in range(ft_coef):
        # 基于角点坐标生成系数
        # 这是一个简化实现，实际可能需要真正的傅里叶变换
        k = i + 1
        
        # 使用角点信息生成系数
        points = np.array(rotated_corners).reshape(4, 2)
        
        # 计算相对于中心的坐标
        rel_points = points - np.array([cx, cy])
        
        # 简化的傅里叶系数计算
        coef_real = np.mean(rel_points[:, 0] * np.cos(2 * np.pi * k * np.arange(4) / 4))
        coef_imag = np.mean(rel_points[:, 0] * np.sin(2 * np.pi * k * np.arange(4) / 4))
        coef_real_y = np.mean(rel_points[:, 1] * np.cos(2 * np.pi * k * np.arange(4) / 4))
        coef_imag_y = np.mean(rel_points[:, 1] * np.sin(2 * np.pi * k * np.arange(4) / 4))
        
        coefficients.extend([coef_real, coef_imag, coef_real_y, coef_imag_y])
    
    return coefficients

def normalize_coordinates(coords, img_width, img_height):
    """将绝对坐标归一化为相对坐标"""
    normalized = []
    for i in range(0, len(coords), 2):
        x = coords[i] / img_width
        y = coords[i + 1] / img_height
        normalized.extend([x, y])
    return normalized

def parse_coco_json(json_file, output_dir, ft_coef=4):
    """
    解析COCO格式的JSON文件
    
    Args:
        json_file: JSON文件路径
        output_dir: 输出标签文件目录
        ft_coef: 傅里叶系数组数
    """
    print(f"📁 解析COCO JSON文件: {json_file}")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建类别ID到索引的映射
    if 'categories' in data:
        cat_id_to_idx = {cat['id']: idx for idx, cat in enumerate(data['categories'])}
        print(f"🏷️ 发现 {len(data['categories'])} 个类别:")
        for cat in data['categories']:
            print(f"   类别 {cat['id']}: {cat['name']}")
    else:
        cat_id_to_idx = {}
    
    # 创建图像ID到信息的映射
    if 'images' in data:
        img_id_to_info = {img['id']: img for img in data['images']}
    else:
        img_id_to_info = {}
    
    # 按图像分组标注
    img_annotations = {}
    if 'annotations' in data:
        for ann in data['annotations']:
            img_id = ann['image_id']
            if img_id not in img_annotations:
                img_annotations[img_id] = []
            img_annotations[img_id].append(ann)
    
    converted_count = 0
    total_objects = 0
    
    # 处理每个图像的标注
    for img_id, annotations in img_annotations.items():
        if img_id not in img_id_to_info:
            print(f"⚠️ 警告: 图像ID {img_id} 的信息缺失")
            continue
        
        img_info = img_id_to_info[img_id]
        img_width = img_info['width']
        img_height = img_info['height']
        img_filename = img_info['file_name']
        
        # 生成标签文件名
        label_filename = Path(img_filename).stem + '.txt'
        label_path = os.path.join(output_dir, label_filename)
        
        labels = []
        
        for ann in annotations:
            # 获取类别索引
            category_id = ann['category_id']
            if category_id in cat_id_to_idx:
                class_idx = cat_id_to_idx[category_id]
            else:
                class_idx = category_id  # 如果没有映射，直接使用ID
            
            # 解析边界框
            if 'rotated_bbox' in ann:
                # 旋转边界框格式
                bbox = ann['rotated_bbox']
            elif 'segmentation' in ann and len(ann['segmentation']) > 0:
                # 分割多边形格式
                if isinstance(ann['segmentation'][0], list) and len(ann['segmentation'][0]) >= 8:
                    bbox = ann['segmentation'][0][:8]  # 取前8个坐标作为四边形
                else:
                    continue
            elif 'bbox' in ann:
                # 标准bbox转换为旋转bbox（角度为0）
                x, y, w, h = ann['bbox']
                bbox = [x + w/2, y + h/2, w, h, 0]  # [cx, cy, w, h, angle]
            else:
                continue
            
            # 转换为傅里叶系数
            try:
                ft_coeffs = rotated_box_to_fourier_coef(bbox, ft_coef)
                
                # 归一化坐标
                normalized_coeffs = [class_idx]
                normalized_coeffs.extend([
                    ft_coeffs[0] / img_width,   # cx
                    ft_coeffs[1] / img_height,  # cy
                ])
                # 系数部分不需要归一化（或使用不同的归一化方法）
                normalized_coeffs.extend(ft_coeffs[2:])
                
                labels.append(normalized_coeffs)
                total_objects += 1
                
            except Exception as e:
                print(f"⚠️ 处理标注失败: {e}")
                continue
        
        # 写入标签文件
        if labels:
            with open(label_path, 'w', encoding='utf-8') as f:
                for label in labels:
                    f.write(' '.join(map(str, label)) + '\n')
            converted_count += 1
    
    print(f"✅ 转换完成:")
    print(f"   处理图像: {converted_count}")
    print(f"   转换对象: {total_objects}")
    print(f"   输出目录: {output_dir}")

def parse_custom_json(json_file, output_dir, ft_coef=4):
    """
    解析自定义格式的JSON文件
    
    自定义格式示例:
    {
        "images": [
            {
                "filename": "image1.jpg",
                "width": 1024,
                "height": 768,
                "annotations": [
                    {
                        "category": 0,
                        "rotated_bbox": [cx, cy, w, h, angle]  # 或 [x1,y1,x2,y2,x3,y3,x4,y4]
                    }
                ]
            }
        ]
    }
    """
    print(f"📁 解析自定义JSON文件: {json_file}")
    
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    os.makedirs(output_dir, exist_ok=True)
    
    converted_count = 0
    total_objects = 0
    
    # 检测JSON格式
    if 'images' in data and isinstance(data['images'], list):
        # 格式1: 包含images列表
        images = data['images']
    elif isinstance(data, list):
        # 格式2: 直接是图像列表
        images = data
    elif isinstance(data, dict) and 'filename' in data:
        # 格式3: 单个图像对象
        images = [data]
    else:
        print("❌ 无法识别的JSON格式")
        return
    
    for img_data in images:
        filename = img_data['filename']
        width = img_data['width']
        height = img_data['height']
        annotations = img_data.get('annotations', [])
        
        # 生成标签文件名
        label_filename = Path(filename).stem + '.txt'
        label_path = os.path.join(output_dir, label_filename)
        
        labels = []
        
        for ann in annotations:
            class_idx = ann['category']
            bbox = ann['rotated_bbox']
            
            try:
                # 转换为傅里叶系数
                ft_coeffs = rotated_box_to_fourier_coef(bbox, ft_coef)
                
                # 归一化坐标
                normalized_coeffs = [class_idx]
                normalized_coeffs.extend([
                    ft_coeffs[0] / width,   # cx
                    ft_coeffs[1] / height,  # cy
                ])
                normalized_coeffs.extend(ft_coeffs[2:])
                
                labels.append(normalized_coeffs)
                total_objects += 1
                
            except Exception as e:
                print(f"⚠️ 处理标注失败 {filename}: {e}")
                continue
        
        # 写入标签文件
        if labels:
            with open(label_path, 'w', encoding='utf-8') as f:
                for label in labels:
                    f.write(' '.join(map(str, label)) + '\n')
            converted_count += 1
    
    print(f"✅ 转换完成:")
    print(f"   处理图像: {converted_count}")
    print(f"   转换对象: {total_objects}")
    print(f"   输出目录: {output_dir}")

def create_sample_json():
    """创建示例JSON文件"""
    sample_data = {
        "info": {
            "description": "旋转目标检测数据集示例",
            "version": "1.0"
        },
        "categories": [
            {"id": 0, "name": "person"},
            {"id": 1, "name": "helmet"},
            {"id": 2, "name": "hardhat"}
        ],
        "images": [
            {
                "id": 1,
                "file_name": "sample1.jpg", 
                "width": 1024,
                "height": 768
            }
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 0,
                "rotated_bbox": [512, 384, 100, 150, 30],  # [cx, cy, w, h, angle]
                "area": 15000
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "segmentation": [[100, 100, 200, 100, 200, 200, 100, 200]],  # 四边形顶点
                "area": 10000
            }
        ]
    }
    
    with open('sample_rotated_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, indent=2, ensure_ascii=False)
    
    print("📝 已创建示例文件: sample_rotated_dataset.json")

def main():
    parser = argparse.ArgumentParser(description='将JSON格式的旋转边界框转换为YOLO-FT训练格式')
    parser.add_argument('--input', '-i', type=str, required=True, help='输入JSON文件路径')
    parser.add_argument('--output', '-o', type=str, required=True, help='输出标签目录路径')
    parser.add_argument('--ft_coef', type=int, default=4, help='傅里叶系数组数 (默认: 4)')
    parser.add_argument('--format', type=str, choices=['coco', 'custom'], default='auto', 
                       help='JSON格式类型 (默认: auto自动检测)')
    parser.add_argument('--create_sample', action='store_true', help='创建示例JSON文件')
    
    args = parser.parse_args()
    
    if args.create_sample:
        create_sample_json()
        return
    
    if not os.path.exists(args.input):
        print(f"❌ 输入文件不存在: {args.input}")
        return
    
    print("🎯 JSON到YOLO-FT标签转换器")
    print(f"📥 输入文件: {args.input}")
    print(f"📤 输出目录: {args.output}")
    print(f"🔢 傅里叶系数组数: {args.ft_coef}")
    
    # 自动检测格式或使用指定格式
    if args.format == 'auto':
        with open(args.input, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'annotations' in data and 'images' in data and 'categories' in data:
            format_type = 'coco'
        else:
            format_type = 'custom'
        
        print(f"🔍 自动检测格式: {format_type}")
    else:
        format_type = args.format
    
    # 执行转换
    if format_type == 'coco':
        parse_coco_json(args.input, args.output, args.ft_coef)
    else:
        parse_custom_json(args.input, args.output, args.ft_coef)
    
    print("\n💡 使用说明:")
    print(f"1. 标签文件已保存到: {args.output}")
    print("2. 每行格式: class_id cx cy coef1_1 coef1_2 coef1_3 coef1_4 ...")
    print("3. cx, cy为归一化的中心坐标")
    print("4. 系数用于描述旋转边界框的形状")

if __name__ == "__main__":
    main()
