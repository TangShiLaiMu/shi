#!/usr/bin/env python3
"""简单检查batch数据"""

import sys
print("开始...", file=sys.stderr)

import torch
print("导入torch成功", file=sys.stderr)

from ultralytics import YOLO
print("导入YOLO成功", file=sys.stderr)

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功", file=sys.stderr)

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}", file=sys.stderr)

# 创建简单的配置
class SimpleArgs:
    def __init__(self):
        self.data = 'datasets/safe.yaml'
        self.batch = 4
        self.imgsz = 640
        self.workers = 0
        self.device = '0'

args = SimpleArgs()

# 手动构建dataloader
from ultralytics.data.build import build_dataloader

try:
    print("构建dataloader...", file=sys.stderr)
    dataloader, dataset = build_dataloader(
        path=data_config['train'],
        imgsz=640,
        batch_size=4,
        stride=32,
        hyp=None,
        augment=False,
        cache=False,
        pad=0.5,
        rect=False,
        rank=-1,
        workers=0,
        shuffle=False,
        seed=0,
        prefix='train: ',
        mode='train',
        data=data_config
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}", file=sys.stderr)
    
    # 获取第一个batch
    for batch in dataloader:
        print("\n" + "="*80)
        print("BATCH 数据检查")
        print("="*80)
        
        if isinstance(batch, dict):
            print(f"\nbatch keys: {list(batch.keys())}")
            
            if 'batch_idx' in batch:
                print(f"\nbatch_idx: {batch['batch_idx'].shape}")
                print(f"  unique: {torch.unique(batch['batch_idx']).tolist()}")
                print(f"  总目标数: {len(batch['batch_idx'])}")
            
            if 'cls' in batch:
                print(f"\ncls: {batch['cls'].shape}")
                print(f"  unique classes: {torch.unique(batch['cls']).tolist()}")
                print(f"  前10个: {batch['cls'][:10].flatten().tolist()}")
            
            if 'bboxes' in batch:
                print(f"\nbboxes: {batch['bboxes'].shape}")
                print(f"  min: {batch['bboxes'].min():.4f}, max: {batch['bboxes'].max():.4f}")
                print(f"  前3个bbox:\n{batch['bboxes'][:3]}")
                
                # 检查是否有有效的bbox
                valid_bboxes = (batch['bboxes'].sum(dim=-1) > 0).sum()
                print(f"  有效bbox数: {valid_bboxes}")
        
        # 只检查第一个batch
        break
    
    print("\n" + "="*80)
    print("✅ 检查完成")
    print("="*80)
    
except Exception as e:
    print(f"\n❌ 错误: {e}", file=sys.stderr)
    import traceback
    traceback.print_exc()

