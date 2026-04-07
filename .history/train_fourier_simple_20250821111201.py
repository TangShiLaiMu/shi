#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
YOLOv8 傅里叶检测模型训练脚本
使用ultralytics Python API的简单版本
"""

from ultralytics import YOLO
import os
import time

def main():
    """主训练函数"""
    
    print("=" * 60)
    print("YOLOv8 傅里叶检测模型训练脚本 (Python API)")
    print("=" * 60)
    print()
    
    print("开始训练傅里叶检测模型...")
    print("模型: ultralytics/cfg/models/v8/yolov8-fourier.yaml")
    print("数据: dataset_config_complete.yaml")
    print("轮数: 100")
    print("批次: 16")
    print("图像尺寸: 640")
    print("设备: 0")
    print("项目: runs")
    print("名称: standard_detection")
    print()
    
    try:
        # 加载模型
        print("加载傅里叶检测模型...")
        try:
            # 尝试加载傅里叶检测模型
            model = YOLO("ultralytics/cfg/models/v8/yolov8-fourier.yaml")
            print("傅里叶检测模型加载成功！")
        except Exception as e:
            print(f"傅里叶模型加载失败: {e}")
            print("尝试使用预训练模型...")
            model = YOLO("yolov8n.pt")
            print("预训练模型加载成功！")
        
        # 开始训练
        print("开始训练...")
        start_time = time.time()
        
        # 傅里叶检测特定参数
        fourier_params = {
            'ft_coef': 10,  # 傅里叶系数项数
            'lamda': 1.0,   # 形状约束超参数
            'd0': 2.0,      # 频域约束超参数
            'ec': 0.3,      # 系数缩放基线偏置
        }
        
        results = model.train(
            data="dataset_config_complete.yaml",
            epochs=100,
            imgsz=640,
            batch=4,
            device=0,
            project="runs",
            name="fourier_detection",  # 更改为傅里叶检测名称
            pretrained=True,
            optimizer="auto",
            lr0=0.01,
            workers=0,
            weight_decay=0.0005,
            warmup_epochs=3.0,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1,
            box=7.5,
            cls=0.5,
            dfl=1.5,
            pose=12.0,
            kobj=2.0,
            label_smoothing=0.0,
            nbs=64,
            overlap_mask=False,
            mask_ratio=4,
            dropout=0.0,
            val=True,
            plots=True,
            exist_ok=True,
            # 傅里叶检测参数
            **fourier_params
        )
        
        end_time = time.time()
        training_time = end_time - start_time
        
        print("=" * 60)
        print("训练成功完成！")
        print(f"训练用时: {training_time:.2f} 秒")
        print("=" * 60)
        print()
        print("模型保存在: runs/standard_detection/weights/")
        print()
        
        # 显示训练结果
        if results:
            print("训练结果摘要:")
            print(f"最佳mAP: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
            print(f"最终损失: {results.results_dict.get('train/box_loss', 'N/A')}")
        
        # 傅里叶检测验证
        print("\n" + "=" * 60)
        print("傅里叶检测验证...")
        print("=" * 60)
        
        try:
            # 在验证集上测试傅里叶检测性能
            val_results = model.val(data="dataset_config_complete.yaml")
            print("验证完成！")
            
            # 测试傅里叶检测功能
            print("\n测试傅里叶检测功能...")
            test_image = "datasets/test.jpg"  # 如果有测试图像的话
            if os.path.exists(test_image):
                predictions = model.predict(test_image, save=True, project="runs", name="fourier_test")
                print(f"傅里叶检测测试完成，结果保存在: runs/fourier_test/")
            
        except Exception as e:
            print(f"傅里叶检测验证失败: {e}")
        
        return True
        
    except Exception as e:
        print("=" * 60)
        print(f"训练失败！错误信息: {e}")
        print("=" * 60)
        print()
        print("请检查:")
        print("1. ultralytics 是否正确安装")
        print("2. 模型配置文件是否存在")
        print("3. 数据集配置文件是否正确")
        print("4. GPU是否可用")
        print("5. 错误详情:", str(e))
        return False

def check_environment():
    """检查训练环境"""
    print("检查训练环境...")
    
    # 检查ultralytics
    try:
        import ultralytics
        print(f"Ultralytics版本: {ultralytics.__version__}")
    except ImportError:
        print("错误: 未安装ultralytics包")
        print("请运行: pip install ultralytics")
        return False
    
    # 检查傅里叶模块
    try:
        from ultralytics.nn.modules import FourierInfer, FourierDetectionLoss
        print("傅里叶检测模块导入成功！")
        print(f"  - FourierInfer: {FourierInfer}")
        print(f"  - FourierDetectionLoss: {FourierDetectionLoss}")
    except ImportError as e:
        print(f"警告: 傅里叶检测模块导入失败: {e}")
        print("将使用标准检测模式")
    
    # 检查傅里叶工具函数
    try:
        from ultralytics.utils.fourier import compute_fourier_coefficients
        print("傅里叶工具函数导入成功！")
    except ImportError as e:
        print(f"警告: 傅里叶工具函数导入失败: {e}")
    
    # 检查配置文件
    model_config = "ultralytics/cfg/models/v8/yolov8-fourier.yaml"
    data_config = "dataset_config_complete.yaml"
    
    if not os.path.exists(model_config):
        print(f"警告: 傅里叶模型配置文件不存在: {model_config}")
        print("将使用预训练模型")
    else:
        print(f"傅里叶模型配置文件存在: {model_config}")
    
    if not os.path.exists(data_config):
        print(f"错误: 数据集配置文件不存在: {data_config}")
        return False
    else:
        print(f"数据集配置文件存在: {data_config}")
    
    print("环境检查完成！")
    return True

if __name__ == "__main__":
    print("YOLOv8 傅里叶检测训练脚本启动...")
    print()
    
    # 检查环境
    if not check_environment():
        print("环境检查失败，请解决上述问题后重试")
        input("按回车键退出...")
        exit(1)
    
    print()
    
    # 开始训练
    success = main()
    
    if success:
        print("训练完成！")
    else:
        print("训练失败！")
    
    print()
    input("按回车键退出...")
