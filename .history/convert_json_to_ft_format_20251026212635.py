#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
JSON标签到FT格式转换工具

用于将包含边界框的JSON文件转换为YOLOv8 FT推理支路所需格式
"""

import json
import numpy as np
import os
from pathlib import Path
import cv2


def fourier_fit_polygon(polygon_points, ft_coef=8):
    """
    使用傅里叶级数拟合多边形边界
    
    Args:
        polygon_points: 多边形顶点坐标 [(x1,y1), (x2,y2), ...]
        ft_coef: 傅里叶系数项数
    
    Returns:
        fourier_coeffs: 傅里叶系数 [a1, b1, a2, b2, ..., an, bn]
        center: 多边形中心点 [cx, cy]
    """
    points = np.array(polygon_points)
    
    # 计算中心点
    center = np.mean(points, axis=0)
    
    # 将点转换为相对于中心的坐标
    relative_points = points - center
    
    # 计算傅里叶系数
    N = len(relative_points)
    fourier_coeffs = []
    
    for k in range(1, ft_coef + 1):
        # 计算第k项傅里叶系数
        ak = 0
        bk = 0
        
        for n in range(N):
            theta = 2 * np.pi * n / N
            ak += relative_points[n, 0] * np.cos(k * theta) / N
            bk += relative_points[n, 1] * np.sin(k * theta) / N
        
        fourier_coeffs.extend([ak, bk])
    
    return fourier_coeffs, center.tolist()


def bbox_to_polygon(bbox, bbox_format='xyxy'):
    """
    将边界框转换为多边形点
    
    Args:
        bbox: 边界框坐标
        bbox_format: 边界框格式 ('xyxy', 'xywh', 'cxcywh')
    
    Returns:
        polygon: 多边形顶点 [(x1,y1), (x2,y2), (x3,y3), (x4,y4)]
    """
    if bbox_format == 'xyxy':
        x1, y1, x2, y2 = bbox
    elif bbox_format == 'xywh':
        x, y, w, h = bbox
        x1, y1, x2, y2 = x, y, x + w, y + h
    elif bbox_format == 'cxcywh':
        cx, cy, w, h = bbox
        x1, y1, x2, y2 = cx - w/2, cy - h/2, cx + w/2, cy + h/2
    
    # 返回矩形的四个顶点（顺时针）
    return [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]


def convert_json_to_ft_labels(json_file, output_dir, img_width=640, img_height=640, ft_coef=8):
    """
    转换JSON标签文件为FT格式
    
    Args:
        json_file: JSON标签文件路径
        output_dir: 输出目录
        img_width, img_height: 图像尺寸（用于归一化）
        ft_coef: 傅里叶系数项数
    """
    with open(json_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理每个图像的标注
    for image_info in data.get('images', []):
        image_id = image_info['id']
        filename = image_info['file_name']
        width = image_info.get('width', img_width)
        height = image_info.get('height', img_height)
        
        # 获取该图像的所有标注
        annotations = [ann for ann in data.get('annotations', []) if ann['image_id'] == image_id]
        
        # 转换标注
        ft_labels = []
        for ann in annotations:
            category_id = ann.get('category_id', 0)
            
            if 'bbox' in ann:
                # 处理边界框
                bbox = ann['bbox']
                polygon = bbox_to_polygon(bbox, 'xywh')  # COCO格式是xywh
            elif 'segmentation' in ann and isinstance(ann['segmentation'], list):
                # 处理分割多边形
                segmentation = ann['segmentation'][0]  # 取第一个多边形
                polygon = [(segmentation[i], segmentation[i+1]) for i in range(0, len(segmentation), 2)]
            else:
                print(f"警告：无法识别的标注格式: {ann}")
                continue
            
            # 拟合傅里叶系数
            fourier_coeffs, center = fourier_fit_polygon(polygon, ft_coef)
            
            # 归一化坐标
            center_norm = [center[0] / width, center[1] / height]
            fourier_coeffs_norm = [coeff / max(width, height) for coeff in fourier_coeffs]
            
            # 构建FT标签格式：class_id center_x center_y fourier_coeffs...
            ft_label = [category_id] + center_norm + fourier_coeffs_norm
            ft_labels.append(ft_label)
        
        # 保存FT格式标签
        label_file = Path(output_dir) / f"{Path(filename).stem}.txt"
        with open(label_file, 'w') as f:
            for label in ft_labels:
                f.write(' '.join(map(str, label)) + '\n')
        
        print(f"已转换: {filename} -> {label_file}")


def main():
    """主函数"""
    # 配置参数
    json_file = "path/to/your/annotations.json"  # 替换为你的JSON文件路径
    output_dir = "ft_labels"
    ft_coef = 8  # 傅里叶系数项数，与yaml配置一致
    
    # 检查JSON文件是否存在
    if not os.path.exists(json_file):
        print(f"错误：找不到JSON文件 {json_file}")
        print("请修改脚本中的json_file路径")
        return
    
    print(f"开始转换JSON标签...")
    print(f"输入文件: {json_file}")
    print(f"输出目录: {output_dir}")
    print(f"傅里叶系数项数: {ft_coef}")
    
    convert_json_to_ft_labels(json_file, output_dir, ft_coef=ft_coef)
    print("转换完成！")


if __name__ == "__main__":
    main()
