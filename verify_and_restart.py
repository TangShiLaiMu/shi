#!/usr/bin/env python3
"""
验证修复并重启训练
"""
import os
import sys
import subprocess

print("=" * 80)
print("🔍 验证 Loss & Assigner 修复")
print("=" * 80)

# 1. 验证参数
print("\n1️⃣  验证 TaskAlignedAssigner 参数...")
try:
    # 需要重新安装才能生效
    print("   卸载旧的 ultralytics 包...")
    subprocess.run([sys.executable, "-m", "pip", "uninstall", "ultralytics", "-y"], 
                   check=False, capture_output=True)
    
    print("   安装本地修改后的包...")
    result = subprocess.run([sys.executable, "-m", "pip", "install", "-e", "."], 
                           capture_output=True, text=True)
    
    if result.returncode == 0:
        print("   ✅ 安装成功")
    else:
        print(f"   ⚠️  安装有警告: {result.stderr[:200]}")
    
    # 验证参数
    from ultralytics.utils.loss import v8DetectionLoss
    from ultralytics import YOLO
    
    model = YOLO('yolov8n.yaml')
    loss_fn = v8DetectionLoss(model.model)
    
    print(f"\n   TaskAlignedAssigner 参数:")
    print(f"   - topk:  {loss_fn.assigner.topk}")
    print(f"   - alpha: {loss_fn.assigner.alpha}")
    print(f"   - beta:  {loss_fn.assigner.beta}")
    
    if (loss_fn.assigner.topk == 10 and 
        loss_fn.assigner.alpha == 0.5 and 
        loss_fn.assigner.beta == 6.0):
        print("\n   ✅ 所有参数已恢复到官方标准！")
    else:
        print("\n   ❌ 参数未生效，请手动检查")
        sys.exit(1)
        
except Exception as e:
    print(f"\n   ❌ 验证失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 2. 清理旧训练结果
print("\n2️⃣  清理旧训练结果...")
if os.path.exists('runs/detect/edgeaware_fixed'):
    import shutil
    shutil.rmtree('runs/detect/edgeaware_fixed')
    print("   ✅ 已删除: runs/detect/edgeaware_fixed")

# 3. 提示重启训练
print("\n3️⃣  准备重启训练")
print("=" * 80)
print("\n✅ 修复验证完成！现在可以重新训练了。")
print("\n推荐命令:")
print("   python train_edgeaware_fixed.py")
print("\n预期改善:")
print("   - Epoch 1 cls_loss: 4538 → <100")
print("   - Epoch 1 Recall:   0.08% → >5%")
print("   - mAP50:            0.00% → >1%")
print("=" * 80)





