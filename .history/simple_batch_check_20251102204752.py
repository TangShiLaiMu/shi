#!/usr/bin/env python3
"""简单检查batch数据"""

import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()



import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()





import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()



import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()





import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()



import sys
print("开始...")

import torch
print("导入torch成功")

from ultralytics import YOLO
print("导入YOLO成功")

# 创建模型和trainer
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
print("模型创建成功")

# 手动创建trainer
from ultralytics.engine.trainer import BaseTrainer
from ultralytics.utils import DEFAULT_CFG
import yaml

# 加载数据配置
with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
    data_config = yaml.safe_load(f)

print(f"数据配置加载成功: nc={data_config['nc']}")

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
from ultralytics.data.build import build_yolo_dataset, build_dataloader

try:
    print("构建dataloader...")
    
    # 创建简单配置对象（添加所有必需的属性）
    class SimpleCfg:
        def __init__(self):
            self.imgsz = 640
            self.rect = False
            self.cache = False
            self.single_cls = False
            self.task = 'detect'
            self.classes = None
            self.fraction = 1.0
            # 数据增强相关
            self.mosaic = 0.0  # 不使用mosaic
            self.mixup = 0.0
            self.copy_paste = 0.0
            self.degrees = 0.0
            self.translate = 0.0
            self.scale = 0.0
            self.shear = 0.0
            self.perspective = 0.0
            self.flipud = 0.0
            self.fliplr = 0.0
            self.hsv_h = 0.0
            self.hsv_s = 0.0
            self.hsv_v = 0.0
    
    cfg = SimpleCfg()
    
    # 首先创建dataset
    dataset = build_yolo_dataset(
        cfg=cfg,
        img_path=data_config['train'],
        batch=4,
        data=data_config,
        mode='train',
        rect=False,
        stride=32
    )
    
    print(f"Dataset创建成功，大小: {len(dataset)}")
    
    # 然后创建dataloader
    dataloader = build_dataloader(
        dataset=dataset,
        batch=4,
        workers=0,
        shuffle=False,
        rank=-1
    )
    
    print(f"✅ Dataloader创建成功，batch数: {len(dataloader)}")
    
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
    print(f"\n❌ 错误: {e}")
    import traceback
    traceback.print_exc()



