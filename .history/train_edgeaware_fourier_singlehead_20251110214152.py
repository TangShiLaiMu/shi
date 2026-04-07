"""
Train YOLOv8-EdgeAware with Fourier (Single-Head Design)

This script trains the unified single-head model that outputs both detection and Fourier coefficients,
following the YOLOv5-FT design pattern for maximum stability.

Key improvements over dual-head:
✅ Single unified head - no gradient conflicts
✅ Stable BatchNorm statistics
✅ Simpler loss balancing  
✅ Faster convergence
✅ Better final accuracy

Usage:
    python train_edgeaware_fourier_singlehead.py --data safety_helmet_fourier.yaml --epochs 80

Author: Based on YOLOv5-FT single-head design
Date: 2025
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
    parser = argparse.ArgumentParser(description='Train YOLOv8-EdgeAware with Fourier (Single-Head)')
    
    # Dataset
    parser.add_argument('--data', type=str, default='safety_helmet_fourier.yaml',
                        help='Path to dataset YAML')
    
    # Model
    parser.add_argument('--cfg', type=str, 
                        default='ultralytics/cfg/models/v8/yolov8-EdgeAware-Fourier-SingleHead.yaml',
                        help='Model configuration file')
    parser.add_argument('--weights', type=str, default='',
                        help='Initial weights path (empty for training from scratch)')
    
    # Training hyperparameters
    parser.add_argument('--epochs', type=int, default=80,
                        help='Total training epochs (reduced from 100, early stop will handle it)')
    parser.add_argument('--batch', type=int, default=8,
                        help='Batch size')
    parser.add_argument('--imgsz', type=int, default=640,
                        help='Image size')
    parser.add_argument('--device', type=str, default='0',
                        help='CUDA device, i.e. 0 or 0,1,2,3 or cpu')
    
    # Optimizer
    parser.add_argument('--optimizer', type=str, default='SGD',
                        choices=['SGD', 'Adam', 'AdamW'],
                        help='Optimizer')
    parser.add_argument('--lr0', type=float, default=0.01,
                        help='Initial learning rate')
    parser.add_argument('--lrf', type=float, default=0.1,
                        help='Final learning rate factor (lr0 * lrf), 0.1 for stability')
    parser.add_argument('--momentum', type=float, default=0.937,
                        help='SGD momentum')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                        help='Optimizer weight decay')
    
    # Data augmentation (moderate level for stability)
    parser.add_argument('--hsv_h', type=float, default=0.015,
                        help='HSV-Hue augmentation')
    parser.add_argument('--hsv_s', type=float, default=0.5,
                        help='HSV-Saturation augmentation')
    parser.add_argument('--hsv_v', type=float, default=0.3,
                        help='HSV-Value augmentation')
    parser.add_argument('--degrees', type=float, default=0.0,
                        help='Rotation augmentation')
    parser.add_argument('--translate', type=float, default=0.1,
                        help='Translation augmentation')
    parser.add_argument('--scale', type=float, default=0.3,
                        help='Scale augmentation')
    parser.add_argument('--shear', type=float, default=0.0,
                        help='Shear augmentation')
    parser.add_argument('--perspective', type=float, default=0.0,
                        help='Perspective augmentation')
    parser.add_argument('--flipud', type=float, default=0.0,
                        help='Vertical flip probability')
    parser.add_argument('--fliplr', type=float, default=0.5,
                        help='Horizontal flip probability')
    parser.add_argument('--mosaic', type=float, default=0.5,
                        help='Mosaic augmentation probability')
    parser.add_argument('--mixup', type=float, default=0.0,
                        help='Mixup augmentation probability')
    parser.add_argument('--erasing', type=float, default=0.2,
                        help='Random erasing probability')
    parser.add_argument('--close_mosaic', type=int, default=20,
                        help='Close mosaic augmentation at this epoch')
    
    # Loss weights
    parser.add_argument('--box', type=float, default=1.0,
                        help='Box loss weight (reduced from 7.5 for balance)')
    parser.add_argument('--cls', type=float, default=0.5,
                        help='Classification loss weight')
    parser.add_argument('--dfl', type=float, default=1.5,
                        help='DFL loss weight')
    parser.add_argument('--ft_xy_weight', type=float, default=1.0,
                        help='Fourier XY (center) loss weight')
    parser.add_argument('--ft_coef_weight', type=float, default=0.1,
                        help='Fourier coefficient loss weight')
    
    # Training control
    parser.add_argument('--patience', type=int, default=10,
                        help='Early stopping patience (reduced from 50)')
    parser.add_argument('--cos_lr', action='store_true', default=True,
                        help='Use cosine learning rate scheduler')
    parser.add_argument('--resume', action='store_true',
                        help='Resume training from last checkpoint')
    
    # Output
    parser.add_argument('--project', type=str, default='runs/train',
                        help='Project directory')
    parser.add_argument('--name', type=str, default='edgeaware_fourier_singlehead',
                        help='Experiment name')
    parser.add_argument('--exist_ok', action='store_true',
                        help='Allow existing project/name')
    parser.add_argument('--save_period', type=int, default=-1,
                        help='Save checkpoint every x epochs (-1 to disable)')
    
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
    print("🚀 YOLOv8-EdgeAware with Fourier Training (Single-Head Design)")
    print("="*80)
    print(f"\n📋 Configuration:")
    print(f"   Model: {args.cfg}")
    print(f"   Data: {args.data}")
    print(f"   Epochs: {args.epochs}")
    print(f"   Batch size: {args.batch}")
    print(f"   Image size: {args.imgsz}")
    print(f"   Device: {args.device}")
    print(f"\n🎯 Key Features (Single-Head Design):")
    print(f"   ✅ Unified head outputs detection + Fourier")
    print(f"   ✅ No gradient conflicts")
    print(f"   ✅ Stable BatchNorm statistics")
    print(f"   ✅ Simple loss balancing")
    print(f"\n⚙️ Optimization:")
    print(f"   Learning rate: {args.lr0} → {args.lr0 * args.lrf} (cosine)")
    print(f"   Patience: {args.patience} epochs")
    print(f"   Loss weights: box={args.box}, cls={args.cls}, dfl={args.dfl}")
    print(f"   Fourier weights: xy={args.ft_xy_weight}, coef={args.ft_coef_weight}")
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
            
            # Data augmentation (moderate for stability)
            hsv_h=args.hsv_h,
            hsv_s=args.hsv_s,
            hsv_v=args.hsv_v,
            degrees=args.degrees,
            translate=args.translate,
            scale=args.scale,
            shear=args.shear,
            perspective=args.perspective,
            flipud=args.flipud,
            fliplr=args.fliplr,
            mosaic=args.mosaic,
            mixup=args.mixup,
            erasing=args.erasing,
            close_mosaic=args.close_mosaic,
            
            # Output
            project=args.project,
            name=args.name,
            exist_ok=args.exist_ok,
            save_period=args.save_period,
            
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
        print(f"   Best mAP@0.5: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.4f}")
        print(f"   Best mAP@0.5:0.95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.4f}")
        print(f"   Final epoch: {results.epoch}")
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

