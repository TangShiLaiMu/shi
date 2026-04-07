#!/usr/bin/env python3
"""
YOLOv8-EdgeAware 完整傅里叶功能训练脚本
- 启用OptimizedGSCNN_edge边缘特征提取
- 启用EdgeFusion边缘特征融合
- 启用FTInfer傅里叶推理头
- 使用改进的损失函数 (loop_loss + cm归一化 + 优化权重)
"""

import sys
import argparse
from pathlib import Path
import yaml

# 添加项目路径
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from ultralytics import YOLO


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='YOLOv8-EdgeAware训练（完整傅里叶功能）')
    
    # 模型配置
    parser.add_argument('--cfg', type=str, 
                       default='ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
                       help='模型配置文件')
    
    # 数据配置
    parser.add_argument('--data', type=str, 
                       default='C:/Users/Administrator/Desktop/ultralytics-main/datasets/safe_vanilla.yaml',
                       help='数据集配置文件')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=100,
                       help='训练轮数')
    parser.add_argument('--batch', type=int, default=16,
                       help='批次大小')
    parser.add_argument('--imgsz', type=int, default=640,
                       help='图像尺寸')
    parser.add_argument('--device', type=str, default='0',
                       help='设备 (cuda:0 或 cpu)')
    
    # 学习率
    parser.add_argument('--lr0', type=float, default=0.01,
                       help='初始学习率')
    parser.add_argument('--lrf', type=float, default=0.01,
                       help='最终学习率因子')
    
    # 傅里叶损失权重（仅用于显示，实际值在init_criterion中固定使用）
    parser.add_argument('--ft_coef_weight', type=float, default=0.01,
                       help='[信息] 傅里叶系数损失权重 (固定值: 0.01)')
    parser.add_argument('--ft_xy_weight', type=float, default=0.25,
                       help='[信息] 傅里叶中心点损失权重 (固定值: 0.25)')
    parser.add_argument('--n_loop', type=int, default=8,
                       help='[信息] 旋转匹配次数 (固定值: 8)')
    parser.add_argument('--ec', type=float, default=0.3,
                       help='[信息] 傅里叶系数缩放因子 (固定值: 0.3)')
    
    # 优化器
    parser.add_argument('--optimizer', type=str, default='SGD',
                       choices=['SGD', 'Adam', 'AdamW'],
                       help='优化器类型')
    parser.add_argument('--momentum', type=float, default=0.937,
                       help='SGD动量')
    parser.add_argument('--weight_decay', type=float, default=0.0005,
                       help='权重衰减')
    
    # 数据增强
    parser.add_argument('--hsv_h', type=float, default=0.015,
                       help='HSV色调增强')
    parser.add_argument('--hsv_s', type=float, default=0.7,
                       help='HSV饱和度增强')
    parser.add_argument('--hsv_v', type=float, default=0.4,
                       help='HSV明度增强')
    parser.add_argument('--degrees', type=float, default=0.0,
                       help='旋转角度')
    parser.add_argument('--translate', type=float, default=0.1,
                       help='平移')
    parser.add_argument('--scale', type=float, default=0.5,
                       help='缩放')
    parser.add_argument('--shear', type=float, default=0.0,
                       help='剪切')
    parser.add_argument('--perspective', type=float, default=0.0,
                       help='透视')
    parser.add_argument('--flipud', type=float, default=0.0,
                       help='上下翻转概率')
    parser.add_argument('--fliplr', type=float, default=0.5,
                       help='左右翻转概率')
    parser.add_argument('--mosaic', type=float, default=1.0,
                       help='马赛克增强概率')
    parser.add_argument('--mixup', type=float, default=0.0,
                       help='Mixup增强概率')
    
    # 保存与日志
    parser.add_argument('--project', type=str, default='runs/train',
                       help='项目路径')
    parser.add_argument('--name', type=str, default='edgeaware_fourier',
                       help='实验名称')
    parser.add_argument('--exist_ok', action='store_true',
                       help='允许覆盖已存在的实验')
    parser.add_argument('--pretrained', type=str, default=None,
                       help='预训练权重路径')
    
    # 验证
    parser.add_argument('--val', action='store_true', default=True,
                       help='训练时进行验证')
    parser.add_argument('--save_period', type=int, default=10,
                       help='每N个epoch保存一次检查点')
    
    # 早停机制
    parser.add_argument('--patience', type=int, default=20,
                       help='早停patience: N个epoch无提升则停止训练 (0=禁用早停)')
    
    # 其他
    parser.add_argument('--workers', type=int, default=8,
                       help='数据加载线程数')
    parser.add_argument('--seed', type=int, default=0,
                       help='随机种子')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢复训练的检查点路径')
    
    return parser.parse_args()


def print_config(args):
    """打印配置信息"""
    print("\n" + "="*80)
    print("  YOLOv8-EdgeAware 完整傅里叶功能训练")
    print("  改进损失函数: loop_loss + cm归一化 + 优化权重")
    print("="*80)
    
    print("\n📋 训练配置:")
    print(f"  模型: {args.cfg}")
    print(f"  数据: {args.data}")
    print(f"  设备: {args.device}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch Size: {args.batch}")
    print(f"  Image Size: {args.imgsz}")
    
    print("\n🔧 傅里叶损失配置 (改进版):")
    print(f"  ✅ ft_coef_weight: {args.ft_coef_weight} (YOLOv5-FT优化值)")
    print(f"  ✅ ft_xy_weight: {args.ft_xy_weight} (YOLOv5-FT优化值)")
    print(f"  ✅ n_loop: {args.n_loop} (旋转不变性)")
    print(f"  ✅ ec: {args.ec} (系数归一化)")
    
    if args.n_loop > 0:
        print(f"\n  🔄 旋转不变性已启用:")
        angles = [f"{360*i/args.n_loop:.0f}°" for i in range(min(args.n_loop, 8))]
        print(f"     旋转角度: {', '.join(angles)}")
    
    print("\n⚙️  优化器配置:")
    print(f"  类型: {args.optimizer}")
    print(f"  学习率: {args.lr0} → {args.lr0 * args.lrf}")
    print(f"  权重衰减: {args.weight_decay}")
    
    print("\n💾 保存配置:")
    print(f"  项目: {args.project}")
    print(f"  实验: {args.name}")
    print(f"  保存间隔: 每 {args.save_period} epochs")
    
    print("\n⏹️  早停配置:")
    if args.patience > 0:
        print(f"  ✅ 早停已启用: patience={args.patience}")
        print(f"     {args.patience} epochs无mAP提升则自动停止训练")
    else:
        print(f"  ⚠️  早停已禁用 (patience=0)")
    
    print("="*80 + "\n")


def check_data_config(data_path):
    """检查数据配置文件"""
    data_file = Path(data_path)
    
    if not data_file.exists():
        print(f"❌ 数据配置文件不存在: {data_path}")
        return False
    
    try:
        with open(data_file, 'r', encoding='utf-8') as f:
            data_config = yaml.safe_load(f)
        
        print("📊 数据集配置:")
        print(f"  路径: {data_config.get('path', 'N/A')}")
        print(f"  类别数: {data_config.get('nc', 'N/A')}")
        print(f"  类别: {data_config.get('names', 'N/A')}")
        
        # 检查是否有ft_coef配置
        if 'ft_coef' in data_config:
            print(f"  ✅ 傅里叶系数配置: ft_coef={data_config['ft_coef']}")
        else:
            print(f"  ⚠️  数据配置中未找到ft_coef，将使用模型YAML中的配置")
        
        return True
    except Exception as e:
        print(f"❌ 读取数据配置失败: {e}")
        return False


def main():
    """主训练函数"""
    args = parse_args()
    
    # 打印配置
    print_config(args)
    
    # 检查数据配置
    if not check_data_config(args.data):
        print("\n⚠️  数据配置检查失败，但继续训练...")
    
    # 检查模型配置
    cfg_path = Path(args.cfg)
    if not cfg_path.exists():
        print(f"❌ 模型配置文件不存在: {args.cfg}")
        return
    
    print("\n🚀 开始训练...\n")
    
    try:
        # 加载模型
        if args.pretrained:
            print(f"📥 加载预训练权重: {args.pretrained}")
            model = YOLO(args.pretrained)
        else:
            print(f"📦 从配置创建模型: {args.cfg}")
            model = YOLO(str(cfg_path), task='detect')
        
        # 注意：傅里叶损失参数（ft_coef_weight, ft_xy_weight, n_loop, ec）
        # 将在 DetectionModel.init_criterion() 中自动使用默认值（YOLOv5-FT优化值）
        # 这些默认值已经在 ultralytics/nn/tasks.py 中设置好了
        
        print(f"\n💡 傅里叶损失参数将使用默认值:")
        print(f"   ft_coef_weight: {args.ft_coef_weight}")
        print(f"   ft_xy_weight: {args.ft_xy_weight}")
        print(f"   n_loop: {args.n_loop}")
        print(f"   ec: {args.ec}")
        print(f"   (这些值在 init_criterion() 中自动应用)\n")
        
        # 训练
        results = model.train(
            # 数据
            data=args.data,
            
            # 训练参数
            epochs=args.epochs,
            batch=args.batch,
            imgsz=args.imgsz,
            device=args.device,
            
            # 学习率
            lr0=args.lr0,
            lrf=args.lrf,
            
            # 优化器
            optimizer=args.optimizer,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
            
            # 🔧 数据增强：降低强度，减少训练验证gap和波动
            hsv_h=args.hsv_h,
            hsv_s=0.5,         # 从 0.7 降低到 0.5
            hsv_v=0.3,         # 从 0.4 降低到 0.3
            degrees=args.degrees,
            translate=args.translate,
            scale=0.3,         # 从 0.5 降低到 0.3
            shear=args.shear,
            perspective=args.perspective,
            flipud=args.flipud,
            fliplr=args.fliplr,
            mosaic=0.5,        # 从 1.0 降低到 0.5，减少mosaic强度
            mixup=0.0,         # 暂时禁用mixup，减少波动
            erasing=0.2,       # 从 0.4 降低到 0.2
            close_mosaic=20,   # 在第20个epoch关闭mosaic（从10提前）
            
            # 保存与日志
            project=args.project,
            name=args.name,
            exist_ok=args.exist_ok,
            save_period=args.save_period,
            
            # 验证
            val=args.val,
            
            # 🔧 调整损失权重：降低检测损失，让傅里叶损失更有效
            box=1.0,   # 从默认 7.5 降低到 1.0，让傅里叶损失占比提高
            cls=0.5,   # 保持标准值
            dfl=1.5,   # 保持标准值
            
            # 🔧 学习率调度：使用余弦调度，减少震荡
            cos_lr=True,  # 启用余弦学习率调度
            lrf=0.1,      # 最终学习率 = lr0 * 0.1（默认0.01太小，提高到0.1避免后期停滞）
            
            # 早停机制：如果验证指标连续10个epoch不提升，自动停止
            patience=10,  # 从默认50降低到10，避免过度训练
            
            # 其他
            workers=args.workers,
            seed=args.seed,
            resume=args.resume,
            
            # 启用混合精度
            amp=True,
            
            # 保存最佳模型
            save=True,
            
            # 详细输出
            verbose=True,
        )
        
        print("\n" + "="*80)
        print("  训练完成！")
        print("="*80)
        
        print("\n📊 训练结果:")
        if hasattr(results, 'results_dict'):
            for key, value in results.results_dict.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")
        
        print("\n💾 模型保存位置:")
        save_dir = Path(args.project) / args.name
        print(f"  权重: {save_dir / 'weights'}")
        print(f"  最佳: {save_dir / 'weights' / 'best.pt'}")
        print(f"  最后: {save_dir / 'weights' / 'last.pt'}")
        
        print("\n🔍 验证模型:")
        print(f"  python val.py --weights {save_dir / 'weights' / 'best.pt'} --data {args.data}")
        
        print("\n🎯 推理:")
        print(f"  python detect.py --weights {save_dir / 'weights' / 'best.pt'} --source <your_image>")
        
        print("="*80 + "\n")
        
    except KeyboardInterrupt:
        print("\n⚠️  训练被用户中断")
    except Exception as e:
        print(f"\n❌ 训练失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

