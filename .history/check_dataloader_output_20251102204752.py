#!/usr/bin/env python3
"""
检查数据加载器的实际输出
验证batch中的bbox格式和范围是否正确
"""
import torch
import yaml
from ultralytics.data import build_yolo_dataset, build_dataloader
from ultralytics.utils import DEFAULT_CFG

def check_dataloader():
    print("="*80)
    print("🔍 检查数据加载器输出")
    print("="*80)
    
    # 加载数据集配置
    data_yaml = '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml'
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    
    print(f"\n数据集配置:")
    print(f"  nc: {data_cfg['nc']}")
    print(f"  train: {data_cfg['train']}")
    
    # 构建数据集
    print(f"\n构建数据集...")
    from types import SimpleNamespace
    
    args = SimpleNamespace(
        data=data_yaml,
        batch=1,
        imgsz=640,
        workers=0,
        rect=False,
        cache=False,
        single_cls=False,
        augment=False,
        hyp=SimpleNamespace(
            mosaic=0.0,
            mixup=0.0,
            copy_paste=0.0,
            degrees=0.0,
            translate=0.0,
            scale=0.0,
            shear=0.0,
            perspective=0.0,
            flipud=0.0,
            fliplr=0.0,
        ),
    )
    
    dataset = build_yolo_dataset(
        args,
        data_cfg['train'],
        batch=1,
        data=data_cfg,
        mode='train',
        rect=False,
    )
    
    print(f"  ✓ 数据集大小: {len(dataset)}")
    
    # 构建数据加载器
    print(f"\n构建数据加载器...")
    dataloader = build_dataloader(
        dataset,
        batch=1,
        workers=0,
        shuffle=False,
        rank=-1,
    )
    
    # 检查前5个batch
    print(f"\n检查前5个batch:")
    for i, batch in enumerate(dataloader):
        if i >= 5:
            break
        
        print(f"\n  Batch {i}:")
        print(f"    图像形状: {batch['img'].shape}")
        print(f"    Batch索引: {batch['batch_idx'].unique()}")
        
        # 检查bbox
        if 'bboxes' in batch:
            bboxes = batch['bboxes']
            cls = batch['cls']
            
            num_objs = len(cls)
            print(f"    目标数量: {num_objs}")
            
            if num_objs > 0:
                print(f"    类别ID: {cls[:5].tolist() if num_objs > 5 else cls.tolist()}")
                print(f"    Bbox形状: {bboxes.shape}")
                print(f"    Bbox示例（前3个）:")
                for j in range(min(3, num_objs)):
                    bbox = bboxes[j]
                    print(f"      [{j}] class={int(cls[j])}, bbox={bbox.tolist()}")
                    
                    # 检查是否归一化
                    if bbox.max() > 1.5:
                        print(f"        ❌ 警告：bbox未归一化！")
                    elif bbox.min() < 0:
                        print(f"        ❌ 警告：bbox有负值！")
                    else:
                        # 转换为像素坐标
                        img_size = 640
                        x, y, w, h = bbox.tolist()
                        w_px = w * img_size
                        h_px = h * img_size
                        print(f"        → 像素尺寸: {w_px:.1f}×{h_px:.1f} px")
                
                # 统计bbox尺寸
                widths = bboxes[:, 2] * 640
                heights = bboxes[:, 3] * 640
                print(f"    Bbox尺寸统计:")
                print(f"      宽度: min={widths.min():.1f}, max={widths.max():.1f}, mean={widths.mean():.1f}")
                print(f"      高度: min={heights.min():.1f}, max={heights.max():.1f}, mean={heights.mean():.1f}")
        else:
            print(f"    ❌ 没有找到'bboxes'字段！")
            print(f"    可用字段: {list(batch.keys())}")
    
    print("\n" + "="*80)
    print("📊 数据加载器检查完成")
    print("="*80)
    print("如果bbox格式正确且归一化，说明数据加载器正常")
    print("如果bbox有问题，需要检查dataset.py中的标签加载逻辑")
    print("="*80)

if __name__ == '__main__':
    try:
        check_dataloader()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()


    
    print("\n" + "="*80)
    print("📊 数据加载器检查完成")
    print("="*80)
    print("如果bbox格式正确且归一化，说明数据加载器正常")
    print("如果bbox有问题，需要检查dataset.py中的标签加载逻辑")
    print("="*80)

if __name__ == '__main__':
    try:
        check_dataloader()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()


    
    print("\n" + "="*80)
    print("📊 数据加载器检查完成")
    print("="*80)
    print("如果bbox格式正确且归一化，说明数据加载器正常")
    print("如果bbox有问题，需要检查dataset.py中的标签加载逻辑")
    print("="*80)

if __name__ == '__main__':
    try:
        check_dataloader()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()

