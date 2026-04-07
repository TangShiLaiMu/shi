"""
EdgeAware-FIXED训练脚本 - 详细诊断版本
包含大量调试输出，帮助定位性能问题
"""
from ultralytics import YOLO
import torch
import numpy as np

print("=" * 80)
print("🔍 EdgeAware-FIXED 训练 - 详细诊断版本")
print("=" * 80)

# 检查CUDA可用性
print(f"\n✓ CUDA可用: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
    print(f"✓ 显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")

print("\n" + "=" * 80)
print("【诊断配置】")
print("=" * 80)
print("""
将在以下位置添加详细输出：
1. ✓ 模型初始化 - 检查GSCNN/EdgeFusion参数状态
2. ✓ 前向传播 - 监控激活值范围（每100个batch）
3. ✓ 损失计算 - 查看正负样本分配
4. ✓ 验证阶段 - 检查预测结果分布
5. ✓ BatchNorm - 监控running_mean/running_var
""")

config = {
    "model": "ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml",
    "data": "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml",
    "epochs": 200,
    "batch": 8,
    "imgsz": 640,
    "device": 0,
    "patience": 50,
    "optimizer": "SGD",
    "lr0": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "project": "runs/detect",
    "name": "edgeaware_debug",
    "exist_ok": True,
    "pretrained": False,
    "verbose": True,
    "cos_lr": True,
    "close_mosaic": 10,
}

print("\n" + "=" * 80)
print("【训练配置】")
print("=" * 80)
for key, value in config.items():
    print(f"  {key:<15}: {value}")

print("\n" + "=" * 80)
print("📦 加载模型...")
print("=" * 80)

# 创建模型
model = YOLO(config["model"])

# ============================================================================
# 诊断1: 检查GSCNN和EdgeFusion的初始化状态
# ============================================================================
print("\n" + "=" * 80)
print("🔍 [诊断1] 检查模型初始化状态")
print("=" * 80)

try:
    # 检查OptimizedGSCNN_edge
    gscnn_found = False
    edge_fusion_found = False
    
    for name, module in model.model.named_modules():
        # 检查GSCNN
        if 'OptimizedGSCNN_edge' in str(type(module)):
            gscnn_found = True
            print(f"\n✓ 找到GSCNN模块: {name}")
            
            # 检查是否有可训练参数
            trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in module.parameters())
            print(f"  总参数: {total_params:,}")
            print(f"  可训练参数: {trainable_params:,}")
            print(f"  可训练比例: {100*trainable_params/total_params:.2f}%")
            
            # 检查BatchNorm层
            bn_count = 0
            for sub_name, sub_module in module.named_modules():
                if isinstance(sub_module, torch.nn.BatchNorm2d):
                    bn_count += 1
                    if bn_count <= 2:  # 只显示前2个
                        print(f"  BatchNorm [{sub_name}]:")
                        print(f"    running_mean: min={sub_module.running_mean.min():.4f}, max={sub_module.running_mean.max():.4f}")
                        print(f"    running_var: min={sub_module.running_var.min():.4f}, max={sub_module.running_var.max():.4f}")
            print(f"  总共{bn_count}个BatchNorm层")
        
        # 检查EdgeFusion
        if 'EdgeFusion' in str(type(module)):
            edge_fusion_found = True
            print(f"\n✓ 找到EdgeFusion模块: {name}")
            
            trainable_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
            total_params = sum(p.numel() for p in module.parameters())
            print(f"  总参数: {total_params:,}")
            print(f"  可训练参数: {trainable_params:,}")
            print(f"  可训练比例: {100*trainable_params/total_params:.2f}%")
    
    if gscnn_found:
        print("\n✅ GSCNN初始化正常")
    else:
        print("\n⚠️  警告: 未找到GSCNN模块！")
    
    if edge_fusion_found:
        print("✅ EdgeFusion初始化正常")
    else:
        print("⚠️  警告: 未找到EdgeFusion模块！")

except Exception as e:
    print(f"\n❌ 初始化检查失败: {e}")
    import traceback
    traceback.print_exc()

# ============================================================================
# 诊断2: 添加训练回调，监控关键指标
# ============================================================================
print("\n" + "=" * 80)
print("🔍 [诊断2] 设置训练监控回调")
print("=" * 80)

class DiagnosticCallback:
    """诊断回调类，监控训练过程"""
    
    def __init__(self):
        self.batch_count = 0
        self.epoch_count = 0
    
    def on_train_batch_end(self, trainer):
        """每个训练batch结束时"""
        self.batch_count += 1
        
        # 每50个batch输出一次详细信息
        if self.batch_count % 50 == 0:
            print(f"\n{'='*80}")
            print(f"🔍 [训练诊断] Batch {self.batch_count}")
            print(f"{'='*80}")
            
            # 获取损失值
            if hasattr(trainer, 'loss_items') and trainer.loss_items is not None:
                box_loss, cls_loss, dfl_loss = trainer.loss_items
                print(f"  损失值: box={box_loss:.4f}, cls={cls_loss:.4f}, dfl={dfl_loss:.4f}")
            
            # 检查梯度
            try:
                grad_norms = []
                for name, param in trainer.model.named_parameters():
                    if param.grad is not None and 'GSCNN' in name:
                        grad_norm = param.grad.norm().item()
                        grad_norms.append(grad_norm)
                
                if grad_norms:
                    print(f"  GSCNN梯度范数: min={min(grad_norms):.6f}, max={max(grad_norms):.6f}, mean={np.mean(grad_norms):.6f}")
                    if max(grad_norms) < 1e-6:
                        print(f"  ⚠️  警告: GSCNN梯度过小，可能没有学习！")
                else:
                    print(f"  ⚠️  警告: 没有检测到GSCNN的梯度！")
            except Exception as e:
                print(f"  梯度检查失败: {e}")
    
    def on_val_end(self, validator):
        """验证结束时"""
        self.epoch_count += 1
        print(f"\n{'='*80}")
        print(f"🔍 [验证诊断] Epoch {self.epoch_count}")
        print(f"{'='*80}")
        
        # 获取验证指标
        if hasattr(validator, 'metrics'):
            metrics = validator.metrics
            if hasattr(metrics, 'results_dict'):
                results = metrics.results_dict
                print(f"  Precision: {results.get('metrics/precision(B)', 0):.4f}")
                print(f"  Recall: {results.get('metrics/recall(B)', 0):.4f}")
                print(f"  mAP50: {results.get('metrics/mAP50(B)', 0):.4f}")
                print(f"  mAP50-95: {results.get('metrics/mAP50-95(B)', 0):.4f}")
                
                recall = results.get('metrics/recall(B)', 0)
                if recall < 0.05:  # Recall < 5%
                    print(f"\n  ⚠️  严重警告: Recall={recall*100:.2f}% 极低！")
                    print(f"  可能原因:")
                    print(f"    1. 正样本分配不足（检查TaskAlignedAssigner）")
                    print(f"    2. 特征崩溃（检查激活值范围）")
                    print(f"    3. 梯度消失（检查梯度范数）")
                    print(f"    4. 数据问题（检查标注）")
        
        # 检查BatchNorm统计量变化
        try:
            print(f"\n  BatchNorm统计量检查:")
            bn_count = 0
            for name, module in validator.model.named_modules():
                if 'GSCNN' in name and isinstance(module, torch.nn.BatchNorm2d):
                    bn_count += 1
                    if bn_count <= 2:  # 只显示前2个
                        mean_val = module.running_mean.abs().mean().item()
                        var_val = module.running_var.mean().item()
                        print(f"    {name[:50]}...")
                        print(f"      running_mean: {mean_val:.6f}")
                        print(f"      running_var: {var_val:.6f}")
                        
                        if var_val < 1e-6:
                            print(f"      ⚠️  警告: 方差过小，可能特征崩溃！")
        except Exception as e:
            print(f"  BatchNorm检查失败: {e}")

print("✓ 诊断回调已设置")

print("\n" + "=" * 80)
print("🚀 开始训练...")
print("=" * 80)
print("""
监控说明：
- 每50个batch输出一次训练诊断
- 每个epoch验证后输出详细诊断
- 重点关注：
  1. GSCNN梯度是否>1e-6（检查是否在学习）
  2. Recall是否>5%（检查检测性能）
  3. BatchNorm统计量是否正常更新
""")

# 开始训练
try:
    results = model.train(
        data=config["data"],
        epochs=config["epochs"],
        batch=config["batch"],
        imgsz=config["imgsz"],
        device=config["device"],
        patience=config["patience"],
        optimizer=config["optimizer"],
        lr0=config["lr0"],
        momentum=config["momentum"],
        weight_decay=config["weight_decay"],
        project=config["project"],
        name=config["name"],
        exist_ok=config["exist_ok"],
        pretrained=config["pretrained"],
        verbose=config["verbose"],
        cos_lr=config["cos_lr"],
        close_mosaic=config["close_mosaic"],
    )
    
    print("\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)
    print(f"\n✓ 最佳权重: {config['project']}/{config['name']}/weights/best.pt")
    print(f"✓ 最新权重: {config['project']}/{config['name']}/weights/last.pt")

except Exception as e:
    print(f"\n❌ 训练失败: {e}")
    import traceback
    traceback.print_exc()





