import os
import torch
from pathlib import Path
import numpy as np
from ultralytics.nn.modules.network.global_state import global_state

def load_bboxes_from_file(label_path, image_size, device=None):
    """从YOLO格式标注文件加载边界框信息
    
    Args:
        label_path: 标注文件路径
        image_size: 图像尺寸 (H, W)
        device: 设备
    
    Returns:
        torch.Tensor: 边界框坐标 [N, 4] (x1, y1, x2, y2)
    """
    H, W = image_size
    bboxes = []
    
    try:
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line in lines:
                values = line.strip().split()
                if len(values) >= 5:  # 确保至少有class和坐标
                    # 转换为x1,y1,x2,y2格式
                    _, x_center, y_center, width, height = map(float, values[:5])
                    
                    # 将归一化坐标转换为实际坐标
                    x1 = int((x_center - width/2) * W)
                    y1 = int((y_center - height/2) * H)
                    x2 = int((x_center + width/2) * W)
                    y2 = int((y_center + height/2) * H)
                    
                    # 确保坐标在有效范围内
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(W, x2), min(H, y2)
                    
                    bboxes.append([x1, y1, x2, y2])
    except Exception as e:
        print(f"加载标注文件出错: {e}")
    
    if bboxes:
        if device:
            return torch.tensor(bboxes, device=device)
        else:
            return torch.tensor(bboxes)
    else:
        if device:
            return torch.zeros((0, 4), device=device)
        else:
            return torch.zeros((0, 4))

def set_bboxes_for_inference(img_path, image_size=None, device=None):
    """为推理设置边界框信息
    
    Args:
        img_path: 图像路径
        image_size: 图像尺寸 (H, W)
        device: 计算设备
    """
    import cv2
    from pathlib import Path
    
    # 生成图像ID（使用文件名作为ID）
    image_id = Path(img_path).stem
    
    # 如果未提供图像尺寸，从图像加载
    if image_size is None:
        try:
            img = cv2.imread(img_path)
            if img is not None:
                image_size = (img.shape[0], img.shape[1])  # H, W
            else:
                print(f"无法加载图像: {img_path}")
                return
        except Exception as e:
            print(f"读取图像尺寸出错: {e}")
            return
    
    # 构建标注文件路径
    label_dir = os.path.join(r'C:\Users\Administrator\Desktop\ultralyticsmain\datasets\labels')
    label_path = os.path.join(label_dir, f"{image_id}.txt")
    
    # 加载边界框
    bboxes = load_bboxes_from_file(label_path, image_size, device)
    
    # 设置全局边界框信息（使用图像ID）
    global_state.set_bboxes(image_id, bboxes, image_size)
    
    print(f"已为图像 {image_id} 设置边界框信息，边界框数量: {len(bboxes)}")

def set_batch_bboxes_for_training(batch, dataset):
    """为训练批次设置边界框信息
    
    Args:
        batch: 训练批次数据
        dataset: 数据集对象
    """
    try:
        batch_idx = batch.get('batch_idx', None)
        if batch_idx is None:
            return
        
        # 获取图像尺寸
        img_shape = batch["img"].shape
        image_size = (img_shape[2], img_shape[3])  # H, W
        device = batch["img"].device
        
        # 获取图像路径并加载边界框
        img_path = dataset.im_files[batch_idx[0]] if len(batch_idx) > 0 else None
        if img_path:
            set_bboxes_for_inference(img_path, image_size, device)
    except Exception as e:
        print(f"为训练批次设置边界框信息出错: {e}")
