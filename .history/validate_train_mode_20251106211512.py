"""
使用训练模式进行验证
避免BatchNorm running stats问题
"""
import torch
from ultralytics import YOLO

print("=" * 80)
print("🔍 对比验证：训练模式 vs Eval模式")
print("=" * 80)

# 加载最佳权重
model_path = 'runs/detect/edgeaware_fixed/weights/best.pt'
data_path = '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'

model = YOLO(model_path)

# ============================================================================
# 测试1：标准验证（eval模式）
# ============================================================================
print("\n【测试1】标准验证（eval模式）")
print("=" * 80)

model.model.eval()

with torch.no_grad():
    results_eval = model.val(
        data=data_path,
        batch=16,
        device=0,
        verbose=False
    )

print(f"\nEval模式结果:")
print(f"  Precision: {results_eval.results_dict.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {results_eval.results_dict.get('metrics/recall(B)', 0):.4f}")
print(f"  mAP50:     {results_eval.results_dict.get('metrics/mAP50(B)', 0):.6f}")
print(f"  mAP50-95:  {results_eval.results_dict.get('metrics/mAP50-95(B)', 0):.6f}")

# ============================================================================
# 测试2：训练模式验证
# ============================================================================
print("\n\n【测试2】训练模式验证")
print("=" * 80)

# 关键：设置为训练模式
model.model.train()

# 但仍然不计算梯度
with torch.no_grad():
    results_train = model.val(
        data=data_path,
        batch=16,
        device=0,
        verbose=False
    )

print(f"\n训练模式结果:")
print(f"  Precision: {results_train.results_dict.get('metrics/precision(B)', 0):.4f}")
print(f"  Recall:    {results_train.results_dict.get('metrics/recall(B)', 0):.4f}")
print(f"  mAP50:     {results_train.results_dict.get('metrics/mAP50(B)', 0):.6f}")
print(f"  mAP50-95:  {results_train.results_dict.get('metrics/mAP50-95(B)', 0):.6f}")

# ============================================================================
# 对比
# ============================================================================
print("\n\n【对比】")
print("=" * 80)

recall_diff = results_train.results_dict.get('metrics/recall(B)', 0) - results_eval.results_dict.get('metrics/recall(B)', 0)
map50_diff = results_train.results_dict.get('metrics/mAP50(B)', 0) - results_eval.results_dict.get('metrics/mAP50(B)', 0)

print(f"\n{'指标':<15} {'Eval模式':<12} {'训练模式':<12} {'差异':<12}")
print("-" * 60)
print(f"{'Recall':<15} {results_eval.results_dict.get('metrics/recall(B)', 0):<12.4f} {results_train.results_dict.get('metrics/recall(B)', 0):<12.4f} {recall_diff:<12.4f}")
print(f"{'mAP50':<15} {results_eval.results_dict.get('metrics/mAP50(B)', 0):<12.6f} {results_train.results_dict.get('metrics/mAP50(B)', 0):<12.6f} {map50_diff:<12.6f}")

print("\n" + "=" * 80)
print("【结论】")
print("=" * 80)

if recall_diff > 0.1:  # 如果训练模式Recall高10%以上
    print(f"\n✅ 训练模式性能显著更好！")
    print(f"   Recall提升: {recall_diff:.2%}")
    print(f"\n   → 问题确认：BatchNorm running stats导致eval模式崩溃")
    print(f"   → 解决方案：")
    print(f"      1. 继续训练到Epoch 50，让running stats收敛")
    print(f"      2. 修改验证器使用训练模式")
    print(f"      3. 使用SyncBatchNorm或LayerNorm替代BatchNorm")
elif recall_diff < 0.05:  # 差异很小
    print(f"\n⚠️ 两种模式性能相近")
    print(f"   → 说明BatchNorm不是主要问题")
    print(f"   → 需要重新分析其他原因")
else:
    print(f"\n📊 训练模式略好")
    print(f"   Recall提升: {recall_diff:.2%}")
    print(f"   → BatchNorm有一定影响，但可能不是唯一原因")

print("=" * 80)

