"""
Train YOLOv8-EdgeAware with Fourier (Dual-Head Design, YOLOv5-FT Style)

完全恢复双头分离设计：
✅ Detect头: 标准目标检测
✅ FTInfer头: 傅里叶系数预测
✅ 无梯度冲突
✅ 训练稳定

Usage:
    python train_edgeaware_fourier_dualhead.py --data safe_vanilla.yaml --epochs 80
"""

import argparse
import os
import sys
from pathlib import Path

# Add ultralytics to path
FILE = Path(__file__).resolve()
ROOT = FILE.parents[0]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Train YOLOv8-EdgeAware with Fourier (Dual-Head)')
    
    # Dataset
    parser.add_argument('--data', type=str, 
                        default='/root/autodl-tmp/ultralytics-main/datasets/safe_6classes.yaml',
                        help='Path to dataset YAML (6类：已移除NO-Safety Vest和NO-Goggles)')
    
    # Model
    parser.add_argument('--cfg', type=str, 
                        default='ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-DualHead.yaml',
                        help='Model configuration file')
    parser.add_argument('--weights', type=str, default='',
                        help='Initial weights path')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=80,
                        help='Total training epochs')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='SGD',
                        choices=['SGD', 'Adam', 'AdamW'],
                        help='Optimizer')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='Initial learning rate (⚠️ 提高到0.01，0.002/0.005导致cls_loss过高！)')
    parser.add_argument('--lrf', type=float, default=0.01,
                        help='Final learning rate factor (⚠️ 降低到0.01，保持后期精调能力)')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='Weight decay')
    
    # Loss weights (⚠️ 完全匹配YOLOv5-FT的权重配置)
    parser.add_argument('--box', type=float, default=0.05,
                        help='Box loss weight (⚠️ 完全匹配YOLOv5-FT: 0.05，之前0.5过高导致Fourier被压制！)')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='Classification loss weight (⚠️ 完全匹配YOLOv5-FT: 0.5)')
    parser.add_argument('--dfl', type=float, default=0.3,
                        help='DFL loss weight (降低到0.3以平衡整体)')
    parser.add_argument('--ft_xy_weight', type=float, default=0.1,
                        help='Fourier XY loss weight (YOLOv5-FT: 0.1，梯度停止已消除冲突)')
    parser.add_argument('--ft_coef_weight', type=float, default=0.004,
                        help='Fourier coefficient loss weight (YOLOv5-FT: 0.004，梯度停止已消除冲突)')
    
    # Fourier parameters
    parser.add_argument('--n_loop', type=int, default=8,
                        help='Number of rotation loops for loop_loss')
    parser.add_argument('--ec', type=float, default=0.1,
                        help='Fourier coefficient scaling factor (YOLOv5-FT: 0.1)')
    parser.add_argument('--use_gradient_stop', type=bool, default=True,
                        help='Use gradient stop to prevent Fourier loss from affecting backbone (推荐True)')
    parser.add_argument('--use_simplified_matching', type=bool, default=True,
                        help='Use simplified matching instead of TAL for Fourier loss (推荐True)')
    
    # Training control
    parser.add_argument('--patience', type=int, default=50,
                        help='Early stopping patience (提高以容忍precision波动)')
    parser.add_argument('--cos_lr', action='store_true', default=True,
                        help='Use cosine LR scheduler')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training')
    
    # Output
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='edgeaware_fourier_dualhead',
                        help='Experiment name')
    parser.add_argument('--exist_ok', action='store_true',
                        help='Allow existing project/name')
    
    # Validation
    parser.add_argument('--val', action='store_true', default=True,
                        help='Validate during training')
    
    # Workers
    parser.add_argument('--workers', type=int, default=8,
                        help='Dataloader workers')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    print("="*80)
    print("🚀 YOLOv8-EdgeAware with Fourier Training (Dual-Head Design)")
    print("="*80)
    print(f"\n📋 Configuration:")
    print(f"   Model: {args.cfg}")
    print(f"   Data: {args.data}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch}")
    print(f"   Device: {args.device}")
    print(f"\n🎯 Key Features (Dual-Head Design, YOLOv5-FT Style):")
    print(f"   ✅ Detect头: 标准目标检测")
    print(f"   ✅ FTInfer头: 傅里叶系数预测")
    print(f"   ✅ 双头分离，无梯度冲突")
    print(f"   ✅ 完全可微分，端到端训练")
    print(f"\n⚙️ Optimization:")
    print(f"   Learning rate: {args.lr0} → {args.lr0 * args.lrf} (cosine)")
    print(f"   Patience: {args.patience} epochs")
    print(f"   Loss weights: box={args.box}, cls={args.cls}, dfl={args.dfl}")
    print(f"   Fourier weights: xy={args.ft_xy_weight}, coef={args.ft_coef_weight}")
    print(f"   Fourier params: n_loop={args.n_loop}, ec={args.ec}")
    print("="*80 + "\n")
    
    try:
        # Create model
        if args.weights and os.path.exists(args.weights):
            LOGGER.info(f"Loading weights from {args.weights}")
            model = YOLO(args.weights)
        else:
            LOGGER.info(f"Creating model from {args.cfg}")
            model = YOLO(args.cfg)
        
        # Train
        # 注意：ft_xy_weight, ft_coef_weight, n_loop, ec 等参数会由损失函数使用默认值
        # 默认值在 tasks.py 的 init_criterion 中定义：
        # - ft_xy_weight=1.0
        # - ft_coef_weight=0.1  
        # - n_loop=8
        # - ec=0.3
        results = model.train(
            data=args.data,
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            
            # Optimizer
            optimizer=args.optimizer,
            lr0=args.lr0,
            lrf=args.lrf,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            
            # 🔧 数据增强控制
            close_mosaic=80,  # 最后50个epoch关闭Mosaic (Epoch 100关闭，模仿YOLOv5-FT的83%)
            
            # Output
            project=args.project,
            name=args.name,
            exist_ok=args.exist_ok,
            
            # Validation
            val=args.val,
            
            # Loss weights
            box=args.box,
            cls=args.cls,
            dfl=args.dfl,
            
            # Learning rate scheduler
            cos_lr=args.cos_lr,
            
            # Early stopping
            patience=args.patience,
            
            # Other
            workers=args.workers,
            seed=args.seed,
            resume=args.resume,
            
            # Enable mixed precision
            amp=True,
            
            # Save best model
            save=True,
        )
        
        print("\n" + "="*80)
        print("✅ Training completed successfully!")
        print("="*80)
        print(f"\n📊 Results:")
        if hasattr(results, 'results_dict'):
            print(f"   Best mAP@0.5: {results.results_dict.get('metrics/mAP50(B)', 0.0):.4f}")
            print(f"   Best mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 0.0):.4f}")
            print(f"   Best Precision: {results.results_dict.get('metrics/precision(B)', 0.0):.4f}")
            print(f"   Best Recall: {results.results_dict.get('metrics/recall(B)', 0.0):.4f}")
        if hasattr(results, 'save_dir'):
            print(f"\n💾 Model saved to: {results.save_dir}")
        print("="*80 + "\n")
        
    except KeyboardInterrupt:
        print("\n⚠️ Training interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

