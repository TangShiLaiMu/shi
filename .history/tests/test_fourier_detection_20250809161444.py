#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
傅里叶检测功能测试脚本

测试傅里叶检测的各个组件和功能
"""

import unittest
import numpy as np
import torch
import tempfile
import os
from pathlib import Path

# 导入傅里叶检测相关模块
try:
    from ultralytics.utils.fourier import (
        compute_fourier_coefficients,
        generate_fourier_curve_from_coeffs,
        fourier_coeffs_to_bbox,
        is_point_inside_fourier_curve
    )
    from ultralytics.utils.fourier_loss import (
        FourierDetectionLoss,
        IoULoss,
        FourierContourLoss
    )
    from ultralytics.nn.modules.head import FTDetect
    FOURIER_AVAILABLE = True
except ImportError as e:
    print(f"傅里叶检测模块导入失败: {e}")
    FOURIER_AVAILABLE = False


class TestFourierFunctions(unittest.TestCase):
    """测试傅里叶功能函数"""
    
    def setUp(self):
        """测试前准备"""
        if not FOURIER_AVAILABLE:
            self.skipTest("傅里叶检测模块不可用")
        
        # 创建测试轮廓数据
        self.test_x = np.array([0, 10, 10, 0, 0])
        self.test_y = np.array([0, 0, 10, 10, 0])
        
        # 创建测试傅里叶系数
        self.test_coeffs = np.array([
            5.0, 5.0,  # 中心点
            5.0, 0.0, 0.0, 0.0,  # a1, b1, c1, d1
            0.0, 5.0, 0.0, 0.0,  # a2, b2, c2, d2
            0.0, 0.0, 0.0, 0.0,  # a3, b3, c3, d3
            0.0, 0.0, 0.0, 0.0,  # a4, b4, c4, d4
            0.0, 0.0, 0.0, 0.0,  # a5, b5, c5, d5
            0.0, 0.0, 0.0, 0.0,  # a6, b6, c6, d6
            0.0, 0.0, 0.0, 0.0,  # a7, b7, c7, d7
            0.0, 0.0, 0.0, 0.0   # a8, b8, c8, d8
        ])
    
    def test_compute_fourier_coefficients(self):
        """测试傅里叶系数计算"""
        try:
            coeffs = compute_fourier_coefficients(self.test_x, self.test_y, terms=8)
            self.assertIsInstance(coeffs, list)
            self.assertEqual(len(coeffs), 4)  # an, bn, cn, dn
            self.assertTrue(all(isinstance(c, np.ndarray) for c in coeffs))
            print("✓ 傅里叶系数计算测试通过")
        except Exception as e:
            self.fail(f"傅里叶系数计算失败: {e}")
    
    def test_generate_fourier_curve(self):
        """测试傅里叶轮廓生成"""
        try:
            x_curve, y_curve = generate_fourier_curve_from_coeffs(self.test_coeffs, 100)
            self.assertIsInstance(x_curve, np.ndarray)
            self.assertIsInstance(y_curve, np.ndarray)
            self.assertEqual(len(x_curve), 100)
            self.assertEqual(len(y_curve), 100)
            print("✓ 傅里叶轮廓生成测试通过")
        except Exception as e:
            self.fail(f"傅里叶轮廓生成失败: {e}")
    
    def test_fourier_coeffs_to_bbox(self):
        """测试傅里叶系数到边界框的转换"""
        try:
            bbox = fourier_coeffs_to_bbox(self.test_coeffs)
            self.assertIsInstance(bbox, tuple)
            self.assertEqual(len(bbox), 4)  # x1, y1, x2, y2
            self.assertTrue(all(isinstance(v, (int, float)) for v in bbox))
            print("✓ 傅里叶系数到边界框转换测试通过")
        except Exception as e:
            self.fail(f"傅里叶系数到边界框转换失败: {e}")
    
    def test_point_inside_contour(self):
        """测试点是否在轮廓内的判断"""
        try:
            # 测试中心点
            is_inside = is_point_inside_fourier_curve(5, 5, self.test_coeffs)
            self.assertIsInstance(is_inside, bool)
            
            # 测试边界外的点
            is_outside = is_point_inside_fourier_curve(20, 20, self.test_coeffs)
            self.assertIsInstance(is_outside, bool)
            
            print("✓ 点是否在轮廓内判断测试通过")
        except Exception as e:
            self.fail(f"点是否在轮廓内判断失败: {e}")


class TestFourierLoss(unittest.TestCase):
    """测试傅里叶损失函数"""
    
    def setUp(self):
        """测试前准备"""
        if not FOURIER_AVAILABLE:
            self.skipTest("傅里叶检测模块不可用")
        
        # 创建测试数据
        self.batch_size = 2
        self.num_detections = 3
        self.nc = 2  # 类别数量
        self.ft_coef = 8
        self.ft_length = 2 + 4 * self.ft_coef
        
        # 创建预测和标签张量
        self.predictions = torch.randn(
            self.batch_size, 
            self.num_detections, 
            self.ft_length + self.nc
        )
        
        self.targets = torch.randn(
            self.batch_size, 
            self.num_detections, 
            self.ft_length + self.nc
        )
        
        # 确保标签在合理范围内
        self.targets[..., :2] = torch.clamp(self.targets[..., :2], 0, 100)  # 中心点坐标
        self.targets[..., 2:] = torch.clamp(self.targets[..., 2:], -10, 10)  # 傅里叶系数
    
    def test_fourier_detection_loss(self):
        """测试傅里叶检测损失函数"""
        try:
            loss_fn = FourierDetectionLoss(
                nc=self.nc,
                ft_coef=self.ft_coef,
                lambda_ft=1.0,
                lambda_cls=1.0,
                lambda_iou=1.0
            )
            
            total_loss, loss_dict = loss_fn(self.predictions, self.targets)
            
            self.assertIsInstance(total_loss, torch.Tensor)
            self.assertIsInstance(loss_dict, dict)
            self.assertIn('total_loss', loss_dict)
            self.assertIn('fourier_loss', loss_dict)
            self.assertIn('classification_loss', loss_dict)
            self.assertIn('iou_loss', loss_dict)
            
            print("✓ 傅里叶检测损失函数测试通过")
        except Exception as e:
            self.fail(f"傅里叶检测损失函数测试失败: {e}")
    
    def test_iou_loss(self):
        """测试IoU损失函数"""
        try:
            loss_fn = IoULoss()
            
            # 创建测试边界框
            boxes1 = torch.tensor([[0, 0, 10, 10], [5, 5, 15, 15]])
            boxes2 = torch.tensor([[2, 2, 12, 12], [8, 8, 18, 18]])
            
            loss = loss_fn(boxes1, boxes2)
            
            self.assertIsInstance(loss, torch.Tensor)
            self.assertTrue(loss.item() >= 0)  # 损失应该非负
            
            print("✓ IoU损失函数测试通过")
        except Exception as e:
            self.fail(f"IoU损失函数测试失败: {e}")
    
    def test_fourier_contour_loss(self):
        """测试傅里叶轮廓损失函数"""
        try:
            loss_fn = FourierContourLoss(num_points=50, lambda_shape=1.0)
            
            # 创建测试傅里叶系数
            ft_pred = torch.randn(self.batch_size, self.num_detections, self.ft_length)
            ft_target = torch.randn(self.batch_size, self.num_detections, self.ft_length)
            
            loss = loss_fn(ft_pred, ft_target)
            
            self.assertIsInstance(loss, torch.Tensor)
            self.assertTrue(loss.item() >= 0)  # 损失应该非负
            
            print("✓ 傅里叶轮廓损失函数测试通过")
        except Exception as e:
            self.fail(f"傅里叶轮廓损失函数测试失败: {e}")


class TestFTDetect(unittest.TestCase):
    """测试傅里叶检测头"""
    
    def setUp(self):
        """测试前准备"""
        if not FOURIER_AVAILABLE:
            self.skipTest("傅里叶检测模块不可用")
    
    def test_ft_detect_creation(self):
        """测试傅里叶检测头创建"""
        try:
            ft_head = FTDetect(
                nc=2,           # 类别数量
                ft_coef=8,      # 傅里叶系数项数
                ch=(256, 512),  # 输入通道数
                inplace=True    # 是否原地操作
            )
            
            self.assertIsInstance(ft_head, FTDetect)
            self.assertEqual(ft_head.nc, 2)
            self.assertEqual(ft_head.ft_coef, 8)
            self.assertEqual(ft_head.ft_length, 2 + 4 * 8)
            
            print("✓ 傅里叶检测头创建测试通过")
        except Exception as e:
            self.fail(f"傅里叶检测头创建失败: {e}")
    
    def test_ft_detect_forward(self):
        """测试傅里叶检测头前向传播"""
        try:
            ft_head = FTDetect(nc=2, ft_coef=4, ch=(256, 512))
            
            # 创建测试输入
            x = [torch.randn(1, 256, 32, 32), torch.randn(1, 512, 16, 16)]
            
            # 前向传播
            output = ft_head(x)
            
            self.assertIsInstance(output, torch.Tensor)
            expected_shape = (1, 3, 16, 16, 2 + 4 * 4 + 2)  # batch, anchors, grid_h, grid_w, ft_length + nc
            self.assertEqual(output.shape, expected_shape)
            
            print("✓ 傅里叶检测头前向传播测试通过")
        except Exception as e:
            self.fail(f"傅里叶检测头前向传播失败: {e}")


class TestFourierIntegration(unittest.TestCase):
    """测试傅里叶检测集成功能"""
    
    def setUp(self):
        """测试前准备"""
        if not FOURIER_AVAILABLE:
            self.skipTest("傅里叶检测模块不可用")
        
        # 创建临时目录
        self.temp_dir = tempfile.mkdtemp()
    
    def tearDown(self):
        """测试后清理"""
        import shutil
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_fourier_workflow(self):
        """测试完整的傅里叶检测工作流程"""
        try:
            # 1. 创建傅里叶检测头
            ft_head = FTDetect(nc=2, ft_coef=4, ch=(256, 512))
            
            # 2. 创建损失函数
            loss_fn = FourierDetectionLoss(nc=2, ft_coef=4)
            
            # 3. 创建测试数据
            batch_size = 2
            num_detections = 3
            ft_length = 2 + 4 * 4
            nc = 2
            
            predictions = torch.randn(batch_size, num_detections, ft_length + nc)
            targets = torch.randn(batch_size, num_detections, ft_length + nc)
            
            # 4. 计算损失
            total_loss, loss_dict = loss_fn(predictions, targets)
            
            # 5. 验证结果
            self.assertIsInstance(total_loss, torch.Tensor)
            self.assertIsInstance(loss_dict, dict)
            self.assertTrue(total_loss.item() >= 0)
            
            print("✓ 傅里叶检测工作流程测试通过")
            
        except Exception as e:
            self.fail(f"傅里叶检测工作流程测试失败: {e}")
    
    def test_fourier_data_export(self):
        """测试傅里叶数据导出"""
        try:
            # 创建示例傅里叶结果
            fourier_results = [
                {
                    'fourier_coeffs': np.random.randn(34).tolist(),
                    'class_id': 0,
                    'confidence': 0.95,
                    'bbox': [10, 10, 50, 50]
                },
                {
                    'fourier_coeffs': np.random.randn(34).tolist(),
                    'class_id': 1,
                    'confidence': 0.87,
                    'bbox': [60, 60, 100, 100]
                }
            ]
            
            # 导出到JSON文件
            import json
            export_path = os.path.join(self.temp_dir, 'fourier_results.json')
            
            with open(export_path, 'w') as f:
                json.dump(fourier_results, f, indent=2)
            
            # 验证文件存在
            self.assertTrue(os.path.exists(export_path))
            
            # 验证文件内容
            with open(export_path, 'r') as f:
                loaded_results = json.load(f)
            
            self.assertEqual(len(loaded_results), 2)
            self.assertIn('fourier_coeffs', loaded_results[0])
            self.assertIn('class_id', loaded_results[0])
            
            print("✓ 傅里叶数据导出测试通过")
            
        except Exception as e:
            self.fail(f"傅里叶数据导出测试失败: {e}")


def run_tests():
    """运行所有测试"""
    if not FOURIER_AVAILABLE:
        print("傅里叶检测模块不可用，跳过测试")
        return
    
    print("开始运行傅里叶检测功能测试...")
    print("=" * 50)
    
    # 创建测试套件
    test_suite = unittest.TestSuite()
    
    # 添加测试类
    test_classes = [
        TestFourierFunctions,
        TestFourierLoss,
        TestFTDetect,
        TestFourierIntegration
    ]
    
    for test_class in test_classes:
        tests = unittest.TestLoader().loadTestsFromTestCase(test_class)
        test_suite.addTests(tests)
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(test_suite)
    
    # 输出测试结果摘要
    print("=" * 50)
    print(f"测试完成: 运行 {result.testsRun} 个测试")
    print(f"失败: {len(result.failures)} 个")
    print(f"错误: {len(result.errors)} 个")
    
    if result.failures:
        print("\n失败的测试:")
        for test, traceback in result.failures:
            print(f"  - {test}: {traceback}")
    
    if result.errors:
        print("\n错误的测试:")
        for test, traceback in result.errors:
            print(f"  - {test}: {traceback}")
    
    return result.wasSuccessful()


if __name__ == "__main__":
    success = run_tests()
    exit(0 if success else 1)
