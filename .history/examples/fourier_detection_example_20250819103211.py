#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
傅里叶检测使用示例 - Anchor-free版本

演示如何使用YOLOv8的傅里叶检测功能进行目标检测和轮廓生成
"""

import cv2
import numpy as np
import torch
from pathlib import Path
import matplotlib.pyplot as plt
from ultralytics import YOLO
from ultralytics.utils.fourier import (
    compute_fourier_coefficients,
    detect_occlusion_by_power_spectrum,
    complete_occluded_contour,
    fourier_contour_to_mask,
    visualize_fourier_spectrum,
    compute_power_spectral_density,
    generate_fourier_curve_from_coeffs
)
from ultralytics.models.yolo.detect.fourier import FourierDetectionPredictor


def demo_fourier_functions():
    """演示傅里叶功能函数"""
    print("=== 傅里叶功能函数演示 ===")
    
    # 创建一个简单的轮廓（矩形）
    x = np.array([0, 10, 10, 0, 0])
    y = np.array([0, 0, 10, 10, 0])
    
    print(f"原始轮廓点: x={x}, y={y}")
    
    # 计算傅里叶系数
    try:
        coeffs = compute_fourier_coefficients(x, y, terms=8)
        print(f"傅里叶系数: {len(coeffs)} 组")
        
        # 从系数重建轮廓
        x_rebuilt, y_rebuilt = generate_fourier_curve_from_coeffs(coeffs, 100)
        print(f"重建轮廓点: {len(x_rebuilt)} 个点")
        
        # 计算边界框
        bbox = fourier_coeffs_to_bbox(coeffs)
        print(f"边界框: {bbox}")
        
        # 测试点是否在轮廓内
        test_point = (5, 5)
        is_inside = is_point_inside_fourier_curve(test_point[0], test_point[1], coeffs)
        print(f"点 {test_point} 在轮廓内: {is_inside}")
        
    except Exception as e:
        print(f"傅里叶计算失败: {e}")


def demo_fourier_detection():
    """演示傅里叶检测功能"""
    print("\n=== 傅里叶检测演示 ===")
    
    # 检查是否有可用的模型
    model_path = "yolov8n.pt"  # 使用YOLOv8 nano模型
    
    if not Path(model_path).exists():
        print(f"模型文件 {model_path} 不存在，请先下载或训练模型")
        return
    
    try:
        # 加载模型
        model = YOLO(model_path)
        print(f"模型加载成功: {model_path}")
        
        # 创建傅里叶检测预测器
        predictor = FourierDetectionPredictor(model)
        print("傅里叶检测预测器创建成功")
        
        # 这里可以添加实际的检测代码
        # 例如：predictor.predict_fourier_contours("path/to/image.jpg")
        
    except Exception as e:
        print(f"傅里叶检测演示失败: {e}")


def visualize_fourier_contours():
    """可视化傅里叶轮廓"""
    print("\n=== 傅里叶轮廓可视化 ===")
    
    # 创建一些示例轮廓
    contours = [
        # 圆形
        {'name': '圆形', 'coeffs': [50, 50, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        # 矩形
        {'name': '矩形', 'coeffs': [50, 50, 20, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]},
        # 三角形
        {'name': '三角形', 'coeffs': [50, 50, 25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]}
    ]
    
    # 创建图像
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, contour in enumerate(contours):
        try:
            # 生成轮廓
            x_curve, y_curve = generate_fourier_curve_from_coeffs(contour['coeffs'], 100)
            
            # 绘制轮廓
            axes[i].plot(x_curve, y_curve, 'b-', linewidth=2)
            axes[i].set_title(contour['name'])
            axes[i].set_xlim(0, 100)
            axes[i].set_ylim(0, 100)
            axes[i].set_aspect('equal')
            axes[i].grid(True)
            
        except Exception as e:
            print(f"绘制轮廓 {contour['name']} 失败: {e}")
            axes[i].text(50, 50, f"绘制失败\n{str(e)}", ha='center', va='center')
    
    plt.tight_layout()
    plt.savefig('fourier_contours_demo.png', dpi=150, bbox_inches='tight')
    print("傅里叶轮廓可视化已保存到: fourier_contours_demo.png")
    plt.show()


def create_fourier_dataset_example():
    """创建傅里叶数据集示例"""
    print("\n=== 傅里叶数据集创建示例 ===")
    
    # 创建示例数据
    dataset_info = {
        'nc': 3,  # 类别数量
        'names': ['circle', 'rectangle', 'triangle'],  # 类别名称
        'ft_coef': 8,  # 傅里叶系数项数
        'ft_length': 2 + 4 * 8,  # 输出长度
        'train': 'path/to/train/images',
        'val': 'path/to/val/images',
        'test': 'path/to/test/images'
    }
    
    # 创建数据集配置文件
    dataset_config = f"""
# 傅里叶检测数据集配置
nc: {dataset_info['nc']}  # 类别数量
names: {dataset_info['names']}  # 类别名称

# 傅里叶检测特定配置
ft_coef: {dataset_info['ft_coef']}  # 傅里叶系数项数
ft_length: {dataset_info['ft_length']}  # 输出长度

# 数据路径
train: {dataset_info['train']}
val: {dataset_info['val']}
test: {dataset_info['test']}
"""
    
    # 保存配置文件
    with open('fourier_dataset.yaml', 'w', encoding='utf-8') as f:
        f.write(dataset_config)
    
    print("傅里叶数据集配置文件已创建: fourier_dataset.yaml")
    print("请根据实际情况修改数据路径")


def training_example():
    """训练示例"""
    print("\n=== 傅里叶检测训练示例 ===")
    
    training_code = '''
# 傅里叶检测训练示例代码

from ultralytics import YOLO
from ultralytics.models.yolo.detect.fourier_trainer import create_fourier_trainer

# 方法1: 使用YOLO类直接训练
model = YOLO('yolov8n.pt')  # 加载预训练模型

# 训练傅里叶检测模型
results = model.train(
    data='fourier_dataset.yaml',  # 数据集配置
    epochs=100,                   # 训练轮数
    imgsz=640,                   # 图像尺寸
    batch=16,                    # 批次大小
    ft_coef=8,                   # 傅里叶系数项数
    ft_lr_multiplier=1.0,        # 傅里叶参数学习率倍数
    lambda_ft=1.0,               # 傅里叶损失权重
    lambda_cls=1.0,              # 分类损失权重
    lambda_iou=1.0               # IoU损失权重
)

# 方法2: 使用傅里叶训练器
trainer = create_fourier_trainer(
    cfg={
        'ft_coef': 8,
        'ft_lr_multiplier': 1.0,
        'lambda_ft': 1.0,
        'lambda_cls': 1.0,
        'lambda_iou': 1.0
    }
)

# 开始训练
results = trainer.train_fourier_detection(
    data='fourier_dataset.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
'''
    
    print("训练示例代码:")
    print(training_code)
    
    # 保存训练示例代码
    with open('fourier_training_example.py', 'w', encoding='utf-8') as f:
        f.write(training_code)
    
    print("训练示例代码已保存到: fourier_training_example.py")


def inference_example():
    """推理示例"""
    print("\n=== 傅里叶检测推理示例 ===")
    
    inference_code = '''
# 傅里叶检测推理示例代码

from ultralytics import YOLO
from ultralytics.models.yolo.detect.fourier import create_fourier_predictor

# 方法1: 使用YOLO类直接推理
model = YOLO('path/to/fourier_model.pt')  # 加载训练好的傅里叶检测模型

# 执行推理
results = model('path/to/image.jpg', conf=0.25, iou=0.45)

# 方法2: 使用傅里叶预测器
predictor = create_fourier_predictor('path/to/fourier_model.pt')

# 预测傅里叶轮廓
fourier_results = predictor.predict_fourier_contours(
    source='path/to/image.jpg',
    conf=0.25,
    iou=0.45
)

# 处理结果
for result in fourier_results:
    print(f"类别: {result['class_name']}")
    print(f"置信度: {result['confidence']:.2f}")
    print(f"傅里叶系数: {result['fourier_coeffs']}")
    print(f"边界框: {result['bbox']}")
    print("---")

# 导出傅里叶数据
predictor.export_fourier_data(fourier_results, 'fourier_results.json')
'''
    
    print("推理示例代码:")
    print(inference_code)
    
    # 保存推理示例代码
    with open('fourier_inference_example.py', 'w', encoding='utf-8') as f:
        f.write(inference_code)
    
    print("推理示例代码已保存到: fourier_inference_example.py")


def fourier_detection_example():
    """傅里叶检测示例"""
    
    # 1. 加载模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8-fourier.yaml')
    
    # 2. 训练模型（如果需要）
    # model.train(data='coco.yaml', epochs=100, imgsz=640)
    
    # 3. 进行预测
    results = model('path/to/image.jpg')
    
    # 4. 处理傅里叶预测结果
    for result in results:
        # 获取傅里叶系数
        if hasattr(result, 'fourier_coeffs'):
            fourier_coeffs = result.fourier_coeffs
            
            # 检测遮挡
            is_occluded, occlusion_ratio = detect_occlusion_by_power_spectrum(
                fourier_coeffs, threshold=0.1
            )
            
            print(f"遮挡检测结果: {is_occluded}, 遮挡程度: {occlusion_ratio:.3f}")
            
            if is_occluded:
                # 补全被遮挡的轮廓
                completed_coeffs = complete_occluded_contour(
                    fourier_coeffs, completion_method="interpolation"
                )
                
                # 生成补全后的掩膜
                mask = fourier_contour_to_mask(completed_coeffs, (640, 640))
                
                # 可视化傅里叶频谱
                visualize_fourier_spectrum(completed_coeffs, "补全后的傅里叶频谱")
                
                print("轮廓已补全")
            else:
                print("未检测到遮挡")


def anchor_free_fourier_example():
    """Anchor-free傅里叶检测示例"""
    
    # 1. 创建模型并添加傅里叶头
    model = YOLO('yolov8n.pt')  # 加载基础模型
    
    # 添加傅里叶推理头
    model.add_fourier_head(ft_coef=10, lamda=1.0, d0=2.0)
    
    # 2. 训练模型
    # model.train(data='coco.yaml', epochs=100, imgsz=640)
    
    # 3. 进行预测
    results = model('path/to/image.jpg')
    
    # 4. 处理结果
    for result in results:
        # 获取检测结果
        boxes = result.boxes
        if boxes is not None:
            print(f"检测到 {len(boxes)} 个目标")
            
            # 获取傅里叶预测结果
            if hasattr(result, 'fourier_preds'):
                fourier_preds = result.fourier_preds
                
                for i, fourier_pred in enumerate(fourier_preds):
                    # fourier_pred: [H, W, 2+4*ft_coef]
                    print(f"目标 {i} 的傅里叶预测形状: {fourier_pred.shape}")
                    
                    # 提取傅里叶系数
                    fourier_coeffs = fourier_pred[..., 2:]  # 排除中心坐标
                    
                    # 检测遮挡
                    is_occluded, occlusion_ratio = detect_occlusion_by_power_spectrum(
                        fourier_coeffs.flatten(), threshold=0.1
                    )
                    
                    print(f"目标 {i} 遮挡检测: {is_occluded}, 遮挡程度: {occlusion_ratio:.3f}")


def contour_fitting_example():
    """轮廓拟合示例 - Anchor-free版本"""
    
    # 生成示例轮廓点
    t = np.linspace(0, 2*np.pi, 100)
    x = 100 + 50*np.cos(t) + 20*np.cos(3*t)  # 添加高频成分
    y = 100 + 50*np.sin(t) + 20*np.sin(3*t)
    
    # 计算傅里叶系数
    coeffs = compute_fourier_coefficients(x, y, terms=10)
    
    # 检测遮挡
    is_occluded, occlusion_ratio = detect_occlusion_by_power_spectrum(
        np.concatenate(coeffs), threshold=0.1
    )
    
    print(f"轮廓遮挡检测: {is_occluded}, 遮挡程度: {occlusion_ratio:.3f}")
    
    # 可视化
    plt.figure(figsize=(12, 4))
    
    # 原始轮廓
    plt.subplot(1, 3, 1)
    plt.plot(x, y, 'b-', label='原始轮廓')
    plt.title('原始轮廓')
    plt.axis('equal')
    plt.legend()
    
    # 傅里叶频谱
    plt.subplot(1, 3, 2)
    visualize_fourier_spectrum(np.concatenate(coeffs), "傅里叶频谱")
    
    # 拟合轮廓
    from ultralytics.utils.fourier import generate_fourier_curve
    x_fit, y_fit = generate_fourier_curve(coeffs, terms=8, num_points=100)
    
    plt.subplot(1, 3, 3)
    plt.plot(x_fit, y_fit, 'r-', label='拟合轮廓')
    plt.title('傅里叶拟合轮廓')
    plt.axis('equal')
    plt.legend()
    
    plt.tight_layout()
    plt.show()


def occlusion_completion_example():
    """遮挡补全示例 - Anchor-free版本"""
    
    # 模拟被遮挡的轮廓（移除部分高频成分）
    t = np.linspace(0, 2*np.pi, 100)
    x = 100 + 50*np.cos(t) + 20*np.cos(3*t)
    y = 100 + 50*np.sin(t) + 20*np.sin(3*t)
    
    # 计算傅里叶系数
    coeffs = compute_fourier_coefficients(x, y, terms=10)
    fourier_coeffs = np.concatenate(coeffs)
    
    # 模拟遮挡（移除高频成分）
    fourier_coeffs[6:] *= 0.1  # 降低高频成分
    
    # 检测遮挡
    is_occluded, occlusion_ratio = detect_occlusion_by_power_spectrum(
        fourier_coeffs, threshold=0.1
    )
    
    print(f"遮挡检测: {is_occluded}, 遮挡程度: {occlusion_ratio:.3f}")
    
    if is_occluded:
        # 补全轮廓
        completed_coeffs = complete_occluded_contour(
            fourier_coeffs, completion_method="interpolation"
        )
        
        # 可视化对比
        plt.figure(figsize=(15, 5))
        
        # 原始轮廓
        plt.subplot(1, 3, 1)
        x_orig, y_orig = generate_fourier_curve_from_coeffs(fourier_coeffs)
        plt.plot(x_orig, y_orig, 'b-', label='被遮挡轮廓')
        plt.title('被遮挡轮廓')
        plt.axis('equal')
        plt.legend()
        
        # 频谱对比
        plt.subplot(1, 3, 2)
        freqs_orig, psd_orig = compute_power_spectral_density(fourier_coeffs)
        freqs_comp, psd_comp = compute_power_spectral_density(completed_coeffs)
        
        plt.plot(freqs_orig, psd_orig, 'b-', label='原始频谱')
        plt.plot(freqs_comp, psd_comp, 'r-', label='补全后频谱')
        plt.title('功率谱密度对比')
        plt.xlabel('频率')
        plt.ylabel('功率')
        plt.legend()
        
        # 补全后轮廓
        plt.subplot(1, 3, 3)
        x_comp, y_comp = generate_fourier_curve_from_coeffs(completed_coeffs)
        plt.plot(x_comp, y_comp, 'r-', label='补全后轮廓')
        plt.title('补全后轮廓')
        plt.axis('equal')
        plt.legend()
        
        plt.tight_layout()
        plt.show()


def main():
    """主函数"""
    print("=== Anchor-free 傅里叶检测示例 ===")
    
    # 运行示例
    contour_fitting_example()
    occlusion_completion_example()
    anchor_free_fourier_example()
    
    print("示例完成！")


if __name__ == "__main__":
    main()
