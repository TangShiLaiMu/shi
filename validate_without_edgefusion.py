"""
验证：禁用EdgeFusion后的性能
目的：验证GSCNN生成的"未学习边缘特征"是否污染了主检测路径
"""
import torch
from ultralytics import YOLO

print("=" * 80)
print("🔍 关键测试：禁用EdgeFusion，验证是否是性能瓶颈")
print("=" * 80)

# 加载最佳权重
model_path = 'runs/detect/edgeaware_fixed/weights/best.pt'
data_path = '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml'

model = YOLO(model_path)

print("\n【配置】")
print(f"  模型: {model_path}")
print(f"  数据: {data_path}")
print(f"  EdgeFusion: 已禁用 (ENABLE_EDGE_FUSION = False)")
print(f"  说明: EdgeFusion将直接返回输入，不融合边缘特征\n")

# 设置为eval模式
model.model.eval()

print("=" * 80)
print("开始验证...")
print("=" * 80)

with torch.no_grad():
    results = model.val(
        data=data_path,
        batch=16,
        device=0,
        verbose=True
    )

print("\n\n" + "=" * 80)
print("【验证结果】EdgeFusion禁用")
print("=" * 80)

precision = results.results_dict.get('metrics/precision(B)', 0)
recall = results.results_dict.get('metrics/recall(B)', 0)
map50 = results.results_dict.get('metrics/mAP50(B)', 0)
map50_95 = results.results_dict.get('metrics/mAP50-95(B)', 0)

print(f"\n  Precision: {precision:.4f}")
print(f"  Recall:    {recall:.4f} ({recall*100:.2f}%)")
print(f"  mAP50:     {map50:.6f}")
print(f"  mAP50-95:  {map50_95:.6f}")

print("\n" + "=" * 80)
print("【对比基线】EdgeFusion启用时的结果")
print("=" * 80)

baseline_recall = 0.0487  # 来自之前的测试
baseline_map50 = 0.00235

print(f"\n  Recall (baseline):    {baseline_recall:.4f} ({baseline_recall*100:.2f}%)")
print(f"  mAP50 (baseline):     {baseline_map50:.6f}")

print("\n" + "=" * 80)
print("【差异分析】")
print("=" * 80)

recall_diff = recall - baseline_recall
map50_diff = map50 - baseline_map50

print(f"\n  Recall变化:  {recall_diff:+.4f} ({recall_diff*100:+.2f}%)")
print(f"  mAP50变化:   {map50_diff:+.6f}")

print("\n" + "=" * 80)
print("【结论】")
print("=" * 80)

if recall_diff > 0.05:  # Recall提升5%以上
    print(f"\n✅ 性能显著提升！")
    print(f"   Recall从 {baseline_recall*100:.2f}% → {recall*100:.2f}% (提升{recall_diff*100:.2f}%)")
    print(f"\n   【关键发现】")
    print(f"   → EdgeFusion融合的边缘特征确实是噪声")
    print(f"   → 原因：GSCNN在torch.no_grad()中，生成的是未学习的随机特征")
    print(f"   → 这些噪声特征污染了主检测路径，导致性能下降")
    print(f"\n   【解决方案】")
    print(f"   1. 保持EdgeFusion禁用，回退到纯YOLOv8")
    print(f"   2. 或：移除GSCNN的no_grad()，让边缘特征学习（需解决OOM）")
    print(f"   3. 或：替换GSCNN为轻量级边缘提取器（Sobel+Canny）")

elif recall_diff < -0.02:  # Recall下降2%以上
    print(f"\n❌ 性能反而下降！")
    print(f"   Recall从 {baseline_recall*100:.2f}% → {recall*100:.2f}% (下降{-recall_diff*100:.2f}%)")
    print(f"\n   → 说明EdgeFusion实际上是有贡献的")
    print(f"   → 问题可能不在边缘特征本身")
    print(f"   → 需要重新分析其他原因")

else:  # 差异不大
    print(f"\n⚠️ 性能基本相同")
    print(f"   Recall变化: {recall_diff*100:+.2f}% (可忽略)")
    print(f"\n   → EdgeFusion的影响不大")
    print(f"   → 性能差的原因在其他地方")
    print(f"\n   【可能的原因】")
    print(f"   1. 主干网络本身训练不足")
    print(f"   2. 损失函数配置问题")
    print(f"   3. 数据增强策略问题")
    print(f"   4. 学习率或优化器配置问题")

print("\n" + "=" * 80)






