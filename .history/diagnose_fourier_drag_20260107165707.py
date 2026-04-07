#!/usr/bin/env python3
"""
深度诊断：为什么Fourier功能拖累主网络
"""

import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
import sys

def check_fourier_head_output():
    """检查FTInfer头的输出分布"""
    print("=" * 80)
    print("1. 检查FTInfer头的输出分布")
    print("=" * 80)
    
    # 加载模型
    from ultralytics import YOLO
    
    try:
        model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
        model = model.model
        
        # 创建虚拟输入
        dummy_input = torch.randn(1, 3, 640, 640)
        
        # 前向传播
        with torch.no_grad():
            outputs = model(dummy_input)
        
        if len(outputs) == 6:
            detect_outputs = outputs[:3]
            fourier_outputs = outputs[3:]
            
            print("\n📊 FTInfer输出统计:")
            for i, ft_out in enumerate(fourier_outputs):
                print(f"\n  P{i+3} (Stride {8 * (2**i)}):")
                print(f"    Shape: {ft_out.shape}")
                
                if ft_out.dim() == 5:  # [bs, na, h, w, ft_length]
                    ft_flat = ft_out.reshape(-1, ft_out.shape[-1])
                else:  # [bs, ft_length, h, w]
                    ft_flat = ft_out.permute(0, 2, 3, 1).reshape(-1, ft_out.shape[1])
                
                # 统计前2维（xy）和后面的系数
                xy_vals = ft_flat[:, :2]
                coef_vals = ft_flat[:, 2:]
                
                print(f"    XY统计:")
                print(f"      Mean: {xy_vals.mean():.4f}, Std: {xy_vals.std():.4f}")
                print(f"      Range: [{xy_vals.min():.4f}, {xy_vals.max():.4f}]")
                print(f"      有NaN: {torch.isnan(xy_vals).any().item()}")
                print(f"      有Inf: {torch.isinf(xy_vals).any().item()}")
                
                print(f"    系数统计:")
                print(f"      Mean: {coef_vals.mean():.4f}, Std: {coef_vals.std():.4f}")
                print(f"      Range: [{coef_vals.min():.4f}, {coef_vals.max():.4f}]")
                print(f"      有NaN: {torch.isnan(coef_vals).any().item()}")
                print(f"      有Inf: {torch.isinf(coef_vals).any().item()}")
                
                # 检查是否所有值都接近0（未训练）
                if coef_vals.abs().mean() < 0.01:
                    print(f"    ⚠️ 系数接近0，可能未有效训练！")
                
                # 检查是否有异常大的值
                if coef_vals.abs().max() > 10:
                    print(f"    ❌ 系数过大，可能梯度爆炸！")
        
        print("\n✅ FTInfer输出检查完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_gradient_magnitude():
    """检查Fourier梯度的大小"""
    print("\n" + "=" * 80)
    print("2. 检查梯度大小（Detection vs Fourier）")
    print("=" * 80)
    
    try:
        from ultralytics import YOLO
        from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss
        
        # 加载模型
        model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
        model = model.model
        
        # 创建虚拟batch
        batch = {
            'img': torch.randn(2, 3, 640, 640),
            'cls': torch.randint(0, 8, (10, 1)).float(),
            'bboxes': torch.rand(10, 4),  # xyxy格式
            'batch_idx': torch.tensor([0,0,0,0,0,1,1,1,1,1]).long(),
        }
        
        # 生成虚拟Fourier targets
        ft_length = 26  # 2 + 4*6
        batch['fourier_targets'] = torch.randn(10, ft_length)
        batch['ft_batch_idx'] = batch['batch_idx']
        
        # 创建损失函数
        loss_fn = ImprovedFourierDetectionLoss(
            model,
            use_gradient_stop=False  # 禁用梯度停止以观察真实梯度
        )
        
        # 前向传播
        outputs = model(batch['img'])
        
        # 计算损失
        total_loss, loss_items = loss_fn(outputs, batch)
        
        # 反向传播
        model.zero_grad()
        total_loss.backward()
        
        # 收集梯度
        neck_grads = []
        backbone_grads = []
        detect_head_grads = []
        fourier_head_grads = []
        
        for name, param in model.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                
                if 'model.9' in name or 'model.10' in name or 'model.11' in name:
                    # Backbone后期层
                    backbone_grads.append(grad_norm)
                elif 'model.1' in name and len(name.split('.')) > 2:
                    # Neck层（SharedNeck架构）
                    if int(name.split('.')[1]) > 10:
                        neck_grads.append(grad_norm)
                elif 'Detect' in name or 'cv2' in name or 'cv3' in name:
                    detect_head_grads.append(grad_norm)
                elif 'FTInfer' in name or 'ft_' in name:
                    fourier_head_grads.append(grad_norm)
        
        print("\n📊 梯度统计:")
        
        if backbone_grads:
            print(f"\n  Backbone (后期层):")
            print(f"    Mean: {np.mean(backbone_grads):.6f}")
            print(f"    Max: {np.max(backbone_grads):.6f}")
            print(f"    总范数: {np.sum(backbone_grads):.6f}")
        
        if neck_grads:
            print(f"\n  Neck:")
            print(f"    Mean: {np.mean(neck_grads):.6f}")
            print(f"    Max: {np.max(neck_grads):.6f}")
            print(f"    总范数: {np.sum(neck_grads):.6f}")
        
        if detect_head_grads:
            print(f"\n  Detect头:")
            print(f"    Mean: {np.mean(detect_head_grads):.6f}")
            print(f"    Max: {np.max(detect_head_grads):.6f}")
            print(f"    总范数: {np.sum(detect_head_grads):.6f}")
        
        if fourier_head_grads:
            print(f"\n  Fourier头:")
            print(f"    Mean: {np.mean(fourier_head_grads):.6f}")
            print(f"    Max: {np.max(fourier_head_grads):.6f}")
            print(f"    总范数: {np.sum(fourier_head_grads):.6f}")
        
        # 计算比例
        if neck_grads:
            neck_total = np.sum(neck_grads)
            detect_total = np.sum(detect_head_grads) if detect_head_grads else 0
            fourier_total = np.sum(fourier_head_grads) if fourier_head_grads else 0
            
            print(f"\n  梯度比例:")
            print(f"    Detect / Neck: {detect_total / neck_total:.4f}")
            print(f"    Fourier / Neck: {fourier_total / neck_total:.4f}")
            
            if fourier_total > neck_total:
                print(f"\n    ❌ 警告: Fourier梯度过大，可能压制Detect！")
            elif fourier_total < neck_total * 0.01:
                print(f"\n    ⚠️ Fourier梯度太小，几乎无影响")
        
        print("\n✅ 梯度检查完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_loss_scale():
    """检查损失的数量级"""
    print("\n" + "=" * 80)
    print("3. 检查损失数量级")
    print("=" * 80)
    
    try:
        from ultralytics import YOLO
        from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss
        
        # 加载模型
        model = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
        model = model.model.train()
        
        # 创建虚拟batch
        batch = {
            'img': torch.randn(2, 3, 640, 640),
            'cls': torch.randint(0, 8, (10, 1)).float(),
            'bboxes': torch.rand(10, 4),
            'batch_idx': torch.tensor([0,0,0,0,0,1,1,1,1,1]).long(),
        }
        
        ft_length = 26
        batch['fourier_targets'] = torch.randn(10, ft_length)
        batch['ft_batch_idx'] = batch['batch_idx']
        
        # 测试不同的梯度停止设置
        for grad_stop in [True, False]:
            print(f"\n{'='*60}")
            print(f"梯度停止: {'ON' if grad_stop else 'OFF'}")
            print('='*60)
            
            loss_fn = ImprovedFourierDetectionLoss(
                model,
                use_gradient_stop=grad_stop,
                ft_xy_weight=0.1,
                ft_coef_weight=0.004
            )
            
            outputs = model(batch['img'])
            total_loss, loss_items = loss_fn(outputs, batch)
            
            # 解析损失
            box_loss = loss_items[0].item()
            cls_loss = loss_items[1].item()
            dfl_loss = loss_items[2].item()
            
            # 获取权重后的损失
            box_weighted = box_loss * 7.5
            cls_weighted = cls_loss * 0.5
            dfl_weighted = dfl_loss * 1.5
            
            detect_total = box_weighted + cls_weighted + dfl_weighted
            
            # Fourier损失（从total_loss推算）
            fourier_loss = total_loss.item() - detect_total
            
            print(f"\n  Detection损失（加权）:")
            print(f"    box: {box_loss:.6f} * 7.5 = {box_weighted:.6f}")
            print(f"    cls: {cls_loss:.6f} * 0.5 = {cls_weighted:.6f}")
            print(f"    dfl: {dfl_loss:.6f} * 1.5 = {dfl_weighted:.6f}")
            print(f"    总计: {detect_total:.6f}")
            
            print(f"\n  Fourier损失（加权）:")
            print(f"    总计: {fourier_loss:.6f}")
            print(f"    占比: {fourier_loss / total_loss.item() * 100:.2f}%")
            
            print(f"\n  总损失: {total_loss.item():.6f}")
            
            if fourier_loss < 0:
                print(f"\n    ⚠️ Fourier损失为负，可能计算有误")
            elif fourier_loss / total_loss.item() < 0.001:
                print(f"\n    ⚠️ Fourier损失占比<0.1%，几乎无影响")
            elif fourier_loss / total_loss.item() > 0.3:
                print(f"\n    ❌ Fourier损失占比>30%，可能过大！")
        
        print("\n✅ 损失数量级检查完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_computational_overhead():
    """检查计算开销"""
    print("\n" + "=" * 80)
    print("4. 检查计算开销")
    print("=" * 80)
    
    try:
        import time
        from ultralytics import YOLO
        
        # 加载Fourier模型
        model_fourier = YOLO('ultralytics/cfg/models/v8/yolov8-Fourier-SharedNeck.yaml')
        model_fourier = model_fourier.model.eval()
        
        # 加载纯YOLOv8
        model_pure = YOLO('yolov8n.yaml')
        model_pure = model_pure.model.eval()
        
        dummy_input = torch.randn(1, 3, 640, 640)
        
        # 预热
        with torch.no_grad():
            _ = model_fourier(dummy_input)
            _ = model_pure(dummy_input)
        
        # 测试Fourier模型
        times_fourier = []
        with torch.no_grad():
            for _ in range(100):
                start = time.time()
                _ = model_fourier(dummy_input)
                times_fourier.append(time.time() - start)
        
        # 测试纯YOLOv8
        times_pure = []
        with torch.no_grad():
            for _ in range(100):
                start = time.time()
                _ = model_pure(dummy_input)
                times_pure.append(time.time() - start)
        
        avg_fourier = np.mean(times_fourier) * 1000  # ms
        avg_pure = np.mean(times_pure) * 1000
        overhead = (avg_fourier - avg_pure) / avg_pure * 100
        
        print(f"\n  纯YOLOv8: {avg_pure:.2f} ms")
        print(f"  Fourier模型: {avg_fourier:.2f} ms")
        print(f"  增加开销: {overhead:.1f}%")
        
        if overhead > 50:
            print(f"\n  ❌ 计算开销过大 (>{50}%)！")
        elif overhead > 20:
            print(f"\n  ⚠️ 计算开销较大 (>{20}%)")
        else:
            print(f"\n  ✅ 计算开销可接受 (<{20}%)")
        
        # 参数量对比
        params_fourier = sum(p.numel() for p in model_fourier.parameters())
        params_pure = sum(p.numel() for p in model_pure.parameters())
        
        print(f"\n  参数量:")
        print(f"    纯YOLOv8: {params_pure / 1e6:.2f}M")
        print(f"    Fourier模型: {params_fourier / 1e6:.2f}M")
        print(f"    增加: {(params_fourier - params_pure) / params_pure * 100:.1f}%")
        
        print("\n✅ 计算开销检查完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_fourier_target_quality():
    """检查Fourier target的质量"""
    print("\n" + "=" * 80)
    print("5. 检查Fourier Target质量")
    print("=" * 80)
    
    try:
        from ultralytics.data.ft_utils import load_ft_coeffs
        import os
        
        # 查找.ft文件
        ft_files = list(Path('datasets/safe_vanilla/train/labels').glob('*.ft'))
        
        if not ft_files:
            print("⚠️ 未找到.ft文件")
            return
        
        print(f"\n找到 {len(ft_files)} 个.ft文件")
        
        # 随机采样10个文件检查
        import random
        sample_files = random.sample(ft_files, min(10, len(ft_files)))
        
        all_coeffs = []
        for ft_file in sample_files:
            coeffs = np.load(ft_file)
            if coeffs.ndim == 2:
                all_coeffs.extend(coeffs)
        
        if all_coeffs:
            all_coeffs = np.array(all_coeffs)
            
            print(f"\n  采样 {len(all_coeffs)} 个目标")
            print(f"\n  XY统计 (前2维):")
            xy = all_coeffs[:, :2]
            print(f"    Mean: {xy.mean():.4f}, Std: {xy.std():.4f}")
            print(f"    Range: [{xy.min():.4f}, {xy.max():.4f}]")
            
            print(f"\n  系数统计 (后24维):")
            coefs = all_coeffs[:, 2:]
            print(f"    Mean: {coefs.mean():.4f}, Std: {coefs.std():.4f}")
            print(f"    Range: [{coefs.min():.4f}, {coefs.max():.4f}]")
            
            # 检查是否有异常值
            if np.isnan(coefs).any():
                print(f"\n    ❌ 发现NaN值！")
            if np.isinf(coefs).any():
                print(f"\n    ❌ 发现Inf值！")
            if coefs.std() < 0.01:
                print(f"\n    ⚠️ 系数方差太小，可能都是相似的形状")
            if coefs.std() > 100:
                print(f"\n    ❌ 系数方差过大，可能有异常值")
        
        print("\n✅ Fourier Target质量检查完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def check_training_logs():
    """检查训练日志，找出性能退化的模式"""
    print("\n" + "=" * 80)
    print("6. 检查训练日志模式")
    print("=" * 80)
    
    try:
        import pandas as pd
        
        # 查找最近的results.csv
        results_files = list(Path('runs/train').glob('*/results.csv'))
        if not results_files:
            print("⚠️ 未找到训练日志")
            return
        
        # 按修改时间排序，取最新的
        latest_result = max(results_files, key=lambda p: p.stat().st_mtime)
        
        print(f"\n分析: {latest_result}")
        
        df = pd.read_csv(latest_result)
        df.columns = df.columns.str.strip()
        
        if len(df) < 30:
            print(f"⚠️ 训练轮数太少 ({len(df)} epochs)")
            return
        
        # 分析Epoch 1-10 vs 30+的性能
        early_epochs = df.iloc[:10]
        late_epochs = df.iloc[29:40] if len(df) > 39 else df.iloc[29:]
        
        metrics = ['train/box_loss', 'train/cls_loss', 'metrics/precision(B)', 'metrics/recall(B)']
        
        print("\n  性能对比 (Epoch 1-10 vs 30+):")
        print(f"  {'指标':<25} {'早期均值':<15} {'后期均值':<15} {'变化':<15}")
        print("  " + "-" * 70)
        
        for metric in metrics:
            if metric in df.columns:
                early_mean = early_epochs[metric].mean()
                late_mean = late_epochs[metric].mean()
                change = late_mean - early_mean
                change_pct = (change / early_mean * 100) if early_mean != 0 else 0
                
                print(f"  {metric:<25} {early_mean:<15.4f} {late_mean:<15.4f} {change:+.4f} ({change_pct:+.1f}%)")
                
                # 判断是否退化
                if 'loss' in metric and change > 0.01:
                    print(f"    ⚠️ 损失上升")
                elif 'precision' in metric or 'recall' in metric:
                    if change < -0.02:
                        print(f"    ❌ 性能退化 > 2%")
        
        print("\n✅ 训练日志分析完成")
        
    except Exception as e:
        print(f"❌ 错误: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主诊断函数"""
    print("\n" + "=" * 80)
    print("🔍 Fourier功能深度诊断")
    print("=" * 80)
    print("\n目标：找出Fourier拖累主网络的根本原因\n")
    
    # 1. 检查FTInfer输出
    check_fourier_head_output()
    
    # 2. 检查梯度大小
    check_gradient_magnitude()
    
    # 3. 检查损失数量级
    check_loss_scale()
    
    # 4. 检查计算开销
    check_computational_overhead()
    
    # 5. 检查Fourier target质量
    check_fourier_target_quality()
    
    # 6. 检查训练日志
    check_training_logs()
    
    # 总结
    print("\n" + "=" * 80)
    print("📝 诊断总结")
    print("=" * 80)
    print("""
可能的拖累原因（按优先级）:
1. ❌ Fourier梯度过大，压制Detection学习
2. ⚠️ Fourier损失权重配置不当
3. ⚠️ FTInfer输出分布异常（NaN/Inf/爆炸）
4. ⚠️ 计算开销过大（>50%）
5. ⚠️ Fourier target质量问题
6. ⚠️ 30轮后梯度衰减导致学习失衡

建议的修复方向：
1. 重新平衡Detection和Fourier的损失权重
2. 检查FTInfer head的初始化
3. 添加梯度裁剪防止爆炸
4. 优化Fourier target生成
5. 考虑分阶段训练（先Detection后Fourier）
    """)

if __name__ == "__main__":
    main()

