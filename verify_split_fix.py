#!/usr/bin/env python3
"""
验证 split 顺序修复
"""

import torch
import sys

print("="*80)
print("🔍 验证 split 顺序修复")
print("="*80)

# 模拟 Detect 头输出
nc = 8  # 类别数
reg_max = 16  # DFL 参数
no = nc + reg_max * 4  # 8 + 64 = 72

print(f"\n📊 参数:")
print(f"   nc (类别数) = {nc}")
print(f"   reg_max = {reg_max}")
print(f"   no (总输出通道) = {no}")

# 创建模拟数据
batch_size = 2
num_anchors = 100
feat = torch.randn(batch_size, no, num_anchors)

print(f"\n🔧 特征图shape: {feat.shape}")
print(f"   [batch_size={batch_size}, no={no}, num_anchors={num_anchors}]")

# 错误的 split（你之前的版本）
print("\n" + "="*80)
print("❌ 错误版本（之前的代码）")
print("="*80)
pred_scores_wrong, pred_distri_wrong = feat.split((nc, reg_max * 4), 1)
print(f"pred_scores shape: {pred_scores_wrong.shape}  (应该是 [{batch_size}, {nc}, {num_anchors}])")
print(f"pred_distri shape: {pred_distri_wrong.shape}  (应该是 [{batch_size}, {reg_max * 4}, {num_anchors}])")
print(f"\n🐛 问题：")
print(f"   - pred_scores 实际是 dist 的前8个通道（bbox数据）")
print(f"   - pred_distri 实际是 dist[8:64] + cls[0:8]（混合数据）")
print(f"   ➜ cls_loss 使用 bbox 数据计算 ➜ 值域错误 ➜ loss 爆炸！")

# 正确的 split（官方版本）
print("\n" + "="*80)
print("✅ 正确版本（官方代码）")
print("="*80)
pred_distri_correct, pred_scores_correct = feat.split((reg_max * 4, nc), 1)
print(f"pred_distri shape: {pred_distri_correct.shape}  (正确: [{batch_size}, {reg_max * 4}, {num_anchors}])")
print(f"pred_scores shape: {pred_scores_correct.shape}  (正确: [{batch_size}, {nc}, {num_anchors}])")
print(f"\n✅ 正确：")
print(f"   - pred_distri = dist[0:64]（纯bbox数据）")
print(f"   - pred_scores = cls[64:72]（纯cls数据）")
print(f"   ➜ cls_loss 使用 cls 数据计算 ➜ 值域正确 ➜ loss 正常！")

# 验证
print("\n" + "="*80)
print("🔬 数值验证")
print("="*80)

# 创建有明确分布的测试数据
test_feat = torch.zeros(1, no, 10)
test_feat[:, :64, :] = 1.0  # dist 部分设为 1.0
test_feat[:, 64:, :] = 2.0  # cls 部分设为 2.0

# 错误版本
s_wrong, d_wrong = test_feat.split((nc, reg_max * 4), 1)
print(f"\n错误版本:")
print(f"   pred_scores 均值 = {s_wrong.mean():.2f}  (实际是dist数据，期望应该是2.0但得到1.0)")
print(f"   pred_distri 均值 = {d_wrong.mean():.2f}  (混合数据)")

# 正确版本  
d_correct, s_correct = test_feat.split((reg_max * 4, nc), 1)
print(f"\n正确版本:")
print(f"   pred_distri 均值 = {d_correct.mean():.2f}  ✅ (纯dist数据，应该是1.0)")
print(f"   pred_scores 均值 = {s_correct.mean():.2f}  ✅ (纯cls数据，应该是2.0)")

# 检查本地代码
print("\n" + "="*80)
print("📝 检查本地代码")
print("="*80)

try:
    with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否使用正确顺序
    if 'pred_distri, pred_scores = ' in content and '(self.reg_max * 4, self.nc), 1' in content:
        print("✅ 本地代码已修复！使用正确的 split 顺序")
        sys.exit(0)
    elif 'pred_scores, pred_distri = ' in content and '(self.nc, self.reg_max * 4), 1' in content:
        print("❌ 本地代码仍然错误！请手动修复")
        print("\n修复方法：")
        print("在 ultralytics/utils/loss.py 第253行，修改为：")
        print("  pred_distri, pred_scores = torch.cat([...]).split((self.reg_max * 4, self.nc), 1)")
        sys.exit(1)
    else:
        print("⚠️  无法确定代码状态，请手动检查 ultralytics/utils/loss.py 第253行")
        sys.exit(2)
        
except FileNotFoundError:
    print("⚠️  找不到 ultralytics/utils/loss.py")
    sys.exit(2)




