#!/usr/bin/env python3
"""
EdgeAware模型训练 - 激进AssignerV4版
如果V3仍然Instances太少，使用此脚本
"""
from ultralytics import YOLO
from ultralytics.utils import loss as loss_module

# 临时覆盖TaskAlignedAssigner参数
original_init = loss_module.v8DetectionLoss.__init__

def aggressive_init(self, model, tal_topk=20, detect_only=False):
    # 调用原始初始化
    original_init(self, model, tal_topk, detect_only)
    
    # 覆盖assigner为更激进的参数
    from ultralytics.utils.tal import TaskAlignedAssigner
    print(f"\n{'='*80}")
    print(f"🔧 应用激进AssignerV4参数:")
    print(f"  topk=100 (原30)")
    print(f"  alpha=0.1 (原0.25)")
    print(f"  beta=2.0 (原3.0)")
    print(f"{'='*80}\n")
    
    self.assigner = TaskAlignedAssigner(
        topk=100,      # 极大增加候选数
        num_classes=self.nc,
        alpha=0.1,     # 几乎只看IoU
        beta=2.0       # 进一步降低置信度要求
    )

loss_module.v8DetectionLoss.__init__ = aggressive_init

print("="*80)
print("🚀 EdgeAware训练 - 激进AssignerV4版")
print("   如果V3参数Instances仍<10，使用此激进版本")
print("="*80)

model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml')

try:
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
        epochs=20,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        patience=50,
        verbose=True,
        plots=True,
        name='edgeaware_assigner_v4_aggressive',
        project='runs/detect',
        exist_ok=True,
        
        # 数据增强
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        scale=0.05,    # 更轻的缩放
        translate=0.02, # 更轻的平移
        degrees=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
    )
    
    print("\n" + "="*80)
    print("✅ 训练完成！")
    print("="*80)
    
except KeyboardInterrupt:
    print("\n⚠️  手动中断训练")
except Exception as e:
    print(f"\n❌ 训练错误: {e}")
    import traceback
    traceback.print_exc()

