#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
OOM问题诊断工具

快速检查：
1. 当前配置是否会OOM
2. 内存优化开关状态
3. 推荐的解决方案
"""

import os
import sys
from pathlib import Path

def check_model3_config():
    """检查 model3.py 的配置"""
    model3_path = Path("ultralytics/nn/modules/network/model3.py")
    
    if not model3_path.exists():
        print("❌ 找不到 model3.py")
        return None
    
    content = model3_path.read_text(encoding='utf-8')
    
    # 检查关键配置
    enable_edge = "ENABLE_EDGE_PIPELINE = True" in content
    use_checkpoint = "USE_GRADIENT_CHECKPOINTING = True" in content
    
    return {
        'enable_edge': enable_edge,
        'use_checkpoint': use_checkpoint,
    }

def check_train_script():
    """检查训练脚本配置"""
    train_path = Path("TRAIN_EDGE_BN_FIXED.py")
    
    if not train_path.exists():
        print("❌ 找不到 TRAIN_EDGE_BN_FIXED.py")
        return None
    
    content = train_path.read_text(encoding='utf-8')
    
    # 提取batch size
    import re
    batch_match = re.search(r"'batch':\s*(\d+)", content)
    batch_size = int(batch_match.group(1)) if batch_match else None
    
    imgsz_match = re.search(r"'imgsz':\s*(\d+)", content)
    imgsz = int(imgsz_match.group(1)) if imgsz_match else None
    
    return {
        'batch_size': batch_size,
        'imgsz': imgsz,
    }

def estimate_memory(config, train_config):
    """估算内存占用"""
    if config is None or train_config is None:
        return None
    
    batch_size = train_config['batch_size'] or 2
    imgsz = train_config['imgsz'] or 640
    
    # 基础YOLOv8n内存
    yolo_base_memory = 2.5 * (imgsz / 640) ** 2  # GB per batch
    
    # 边缘模块内存
    edge_memory = 0
    if config['enable_edge']:
        edge_memory = 6.5 * (imgsz / 640) ** 2  # GB per batch
        if config['use_checkpoint']:
            edge_memory *= 0.65  # 梯度检查点减少35%
    
    # 总内存 = (YOLO + 边缘) × batch_size × 1.2（开销）
    total_memory = (yolo_base_memory + edge_memory) * batch_size * 1.2
    
    return {
        'yolo_per_batch': yolo_base_memory,
        'edge_per_batch': edge_memory,
        'total': total_memory,
        'batch_size': batch_size,
    }

def main():
    print("="*80)
    print("🔍 OOM问题诊断工具")
    print("="*80)
    print()
    
    # 检查model3配置
    print("📋 检查 model3.py 配置...")
    config = check_model3_config()
    if config:
        print(f"  ENABLE_EDGE_PIPELINE:       {'✅ True' if config['enable_edge'] else '⚠️  False'}")
        print(f"  USE_GRADIENT_CHECKPOINTING: {'✅ True' if config['use_checkpoint'] else '⚠️  False'}")
    print()
    
    # 检查训练脚本
    print("📋 检查训练脚本配置...")
    train_config = check_train_script()
    if train_config:
        print(f"  batch_size: {train_config['batch_size']}")
        print(f"  imgsz:      {train_config['imgsz']}")
    print()
    
    # 估算内存
    if config and train_config:
        print("📊 内存占用估算...")
        memory = estimate_memory(config, train_config)
        if memory:
            print(f"  YOLOv8基础:    {memory['yolo_per_batch']:.1f} GB/batch")
            print(f"  边缘模块:      {memory['edge_per_batch']:.1f} GB/batch")
            print(f"  Batch size:    {memory['batch_size']}")
            print(f"  预估总内存:    {memory['total']:.1f} GB")
            print()
            
            # 判断是否会OOM
            gpu_memory = 24  # 假设24GB GPU
            if memory['total'] > gpu_memory * 0.9:
                print("❌ 警告：预计会OOM！")
                print(f"   需要 {memory['total']:.1f} GB，但只有 {gpu_memory} GB")
                print()
                print("💡 推荐方案：")
                
                if config['enable_edge']:
                    print("  方案1：禁用边缘流程（最快）")
                    print("    修改 model3.py: ENABLE_EDGE_PIPELINE = False")
                    print(f"    预计内存: {memory['yolo_per_batch'] * memory['batch_size'] * 1.2:.1f} GB")
                    print()
                    
                    print("  方案2：降低batch size")
                    new_batch = max(1, int(memory['batch_size'] * gpu_memory * 0.85 / memory['total']))
                    print(f"    修改 TRAIN_EDGE_BN_FIXED.py: batch={new_batch}")
                    print(f"    预计内存: {memory['total'] * new_batch / memory['batch_size']:.1f} GB")
                    print()
                    
                    print("  方案3：降低图像尺寸")
                    new_imgsz = int(train_config['imgsz'] * 0.8)
                    print(f"    修改 TRAIN_EDGE_BN_FIXED.py: imgsz={new_imgsz}")
                    print(f"    预计内存: {memory['total'] * (new_imgsz / train_config['imgsz'])**2:.1f} GB")
                else:
                    print("  方案1：降低batch size")
                    new_batch = max(1, int(memory['batch_size'] * gpu_memory * 0.85 / memory['total']))
                    print(f"    修改 TRAIN_EDGE_BN_FIXED.py: batch={new_batch}")
                    print()
            else:
                print("✅ 预计不会OOM")
                print(f"   需要 {memory['total']:.1f} GB / {gpu_memory} GB ({memory['total']/gpu_memory*100:.1f}%)")
    
    print()
    print("="*80)
    print("详细解决方案请查看: OOM_SOLUTION_GUIDE.md")
    print("="*80)

if __name__ == '__main__':
    main()
