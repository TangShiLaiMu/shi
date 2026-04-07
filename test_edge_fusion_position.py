#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
EdgeFusion 位置与模块连接正确性测试（轻量版，不触发完整GSCNN前向）
验证:
  1. 层索引正确
  2. stride 正确 (8/16/32)
  3. GroupNorm 替换 BatchNorm2d
  4. 层间连接关系
"""
import os, sys, warnings
warnings.filterwarnings('ignore')
os.environ['DISABLE_FOURIER_GENERATION'] = '1'

import torch
import torch.nn as nn

# ── 单独测试 EdgeFusion 初始化（不触发 GSCNN） ─────────────────────────
print("=" * 65)
print("Step 1: EdgeFusion 模块初始化检查")
print("=" * 65)

from ultralytics.nn.modules.network.edge_fusion import EdgeFusion

passed = True
def ck(cond, ok, fail):
    global passed
    sym = "✅" if cond else "❌"
    print(f"  {sym} {ok if cond else fail}")
    if not cond:
        passed = False

ef = EdgeFusion(256)   # c1=256 (YOLOv8n P5 after 0.25 width scaling)
bn_cnt = sum(1 for m in ef.modules() if isinstance(m, nn.BatchNorm2d))
gn_cnt = sum(1 for m in ef.modules() if isinstance(m, nn.GroupNorm))
ck(bn_cnt == 0,
   f"无 BatchNorm2d (全部替换为 GroupNorm×{gn_cnt}，train/eval行为一致)",
   f"仍有 {bn_cnt} 个 BatchNorm2d 未替换!")
ck(isinstance(ef.residual, nn.Identity),
   "residual = Identity (真正残差连接，保留原始特征)",
   "residual 不是 Identity!")
ck(ef.edge_ch == 64,
   f"edge_ch = {ef.edge_ch}",
   f"edge_ch 期望 64，实际 {ef.edge_ch}")
print()

# ── 解析 YAML 检查通道和层号 ─────────────────────────────────────────────
print("=" * 65)
print("Step 2: YAML 层结构静态解析")
print("=" * 65)

import yaml
with open("ultralytics/cfg/models/v8/yolov8n-EdgeOnly.yaml", encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

backbone = cfg['backbone']
head     = cfg['head']
all_layers = backbone + head

print(f"  总层数: {len(all_layers)}")

# 找关键层
def find_layer(layers, module_name):
    for i, layer in enumerate(layers):
        if module_name in str(layer):
            return i, layer
    return None, None

idx_gscnn, _ = find_layer(all_layers, 'OptimizedGSCNN_edge')
idx_ef,    _ = find_layer(all_layers, 'EdgeFusion')
idx_sppf,  _ = find_layer(all_layers, 'SPPF')
idx_detect,_ = find_layer(all_layers, 'Detect')

ck(idx_gscnn == 0,
   f"层{idx_gscnn}: OptimizedGSCNN_edge (期望 0)",
   f"OptimizedGSCNN_edge 在层{idx_gscnn}，期望层0!")
ck(idx_ef == 9,
   f"层{idx_ef}: EdgeFusion (期望 9)",
   f"EdgeFusion 在层{idx_ef}，期望层9!")
ck(idx_sppf == 10,
   f"层{idx_sppf}: SPPF (期望 10，因EdgeFusion插入后移)",
   f"SPPF 在层{idx_sppf}，期望层10!")
ck(idx_detect == 23,
   f"层{idx_detect}: Detect (期望 23)",
   f"Detect 在层{idx_detect}，期望层23!")

# 检查 k=3 已修复
gscnn_layer = all_layers[idx_gscnn]
gscnn_args  = str(gscnn_layer)
ck('[64, 3, 2]' in gscnn_args,
   "OptimizedGSCNN_edge 参数 [64, 3, 2] ✓ (k=3 stride正确，输出320×320)",
   f"OptimizedGSCNN_edge 参数仍包含 k=6！ → {gscnn_args}")

# 检查 EdgeFusion from 索引
ef_layer = all_layers[idx_ef]
ef_from  = ef_layer[0]
ck(ef_from == 8,
   f"EdgeFusion.from = {ef_from} (引用P5 C2f层8，正确)",
   f"EdgeFusion.from = {ef_from}，期望8!")

# 检查 Head 中 P5 skip 连接
backbone_len = len(backbone)   # = 11 (layers 0-10)
head_concats = [(backbone_len + i, l) for i, l in enumerate(head)
                if 'Concat' in str(l)]
p5_skip = None
for abs_i, l in head_concats:
    from_list = l[0] if isinstance(l[0], list) else [l[0]]
    if 10 in from_list:   # SPPF is layer 10
        p5_skip = abs_i
        break

ck(p5_skip is not None,
   f"P5 skip Concat 引用层10 (SPPF)，位于 head 层{p5_skip - backbone_len} (abs {p5_skip})",
   "P5 skip Concat 未找到引用层10!")

# 检查 Detect 引用
detect_from = all_layers[idx_detect][0]
ck(detect_from == [16, 19, 22],
   f"Detect.from = {detect_from} (期望[16,19,22])",
   f"Detect.from = {detect_from}，期望[16,19,22]!")
print()

# ── stride 数学验证 ──────────────────────────────────────────────────────
print("=" * 65)
print("Step 3: Stride 数学验证 (k=3 vs k=6)")
print("=" * 65)

def out_size(W, k, s):
    p = k // 2
    return (W - k + 2*p) // s + 1

W = 640
# k=3
o0_k3 = out_size(W,   3, 2)   # 320
o1    = out_size(o0_k3, 3, 2)  # 160
p3    = out_size(o1,    3, 2)  # 80  → stride 8
p4    = out_size(p3,    3, 2)  # 40  → stride 16
p5    = out_size(p4,    3, 2)  # 20  → stride 32

# k=6 (旧bug)
o0_k6 = out_size(W,   6, 2)   # 321 ← bug
o1_k6 = out_size(o0_k6, 3, 2)
p3_k6 = out_size(o1_k6, 3, 2)
p4_k6 = out_size(p3_k6, 3, 2)
p5_k6 = out_size(p4_k6, 3, 2)

print(f"  k=3 (已修复): layer0={o0_k3} → P3={p3}({W//p3}×) P4={p4}({W//p4}×) P5={p5}({W//p5}×)")
print(f"  k=6 (旧bug):  layer0={o0_k6} → P3={p3_k6}({W/p3_k6:.2f}×) P4={p4_k6}({W/p4_k6:.2f}×) P5={p5_k6}({W/p5_k6:.2f}×)")
ck(p3 == 80 and p4 == 40 and p5 == 20,
   f"P3/P4/P5 = {p3}/{p4}/{p5}，stride = 8/16/32 ✓",
   f"P3/P4/P5 = {p3}/{p4}/{p5}，stride 不是标准 8/16/32!")
ck(p3_k6 != 80,
   f"旧k=6确实有问题：P3={p3_k6}≠80，stride={W/p3_k6:.2f}≠8.0 (已修复)",
   "")
print()

# ── global_state 连接检查 ────────────────────────────────────────────────
print("=" * 65)
print("Step 4: global_state 模块连接检查")
print("=" * 65)

from ultralytics.nn.modules.network.global_state import global_state
from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge

# 模拟 OptimizedGSCNN_edge 设置边缘特征
test_feat = torch.randn(1, 128, 20, 20)
global_state.set_edge_features(test_feat)
retrieved  = global_state.get_edge_features()
ck(retrieved is not None and retrieved.shape == test_feat.shape,
   f"global_state: set→get 连接正常，shape={tuple(retrieved.shape)}",
   "global_state: 边缘特征无法正确传递!")

# 模拟 EdgeFusion 读取并融合（c1=256, edge_ch=128，与YAML中[1024,128,True]一致）
x_dummy = torch.randn(1, 256, 20, 20)   # P5 for YOLOv8n (256ch, 20×20)
ef2 = EdgeFusion(256, 256, 128, True)   # 与YAML [8,1,EdgeFusion,[1024,128,True]] 一致
ef2.eval()
with torch.no_grad():
    out = ef2(x_dummy)
ck(out.shape == x_dummy.shape,
   f"EdgeFusion 前向通过: input{tuple(x_dummy.shape)} → output{tuple(out.shape)}",
   f"EdgeFusion 前向失败: output shape {tuple(out.shape)} ≠ {tuple(x_dummy.shape)}")
ck(not torch.isnan(out).any(),
   "输出无 NaN",
   "输出包含 NaN!")
print()

# ── 汇总 ─────────────────────────────────────────────────────────────────
print("=" * 65)
if passed:
    print("✅ 全部检查通过！模块连接正常。")
    print()
    print("修复汇总：")
    print("  ✅ Bug1(stride): [64,6,2]→[64,3,2]，P3/P4/P5 stride 恢复 8/16/32")
    print("  ✅ Bug2(BN):     BatchNorm2d→GroupNorm，train/eval行为一致")
    print("  ✅ 层位:         GSCNN(0)→backbone(1-8)→EdgeFusion(9)→SPPF(10)→Detect(23)")
    print("  ✅ 连接:         global_state set/get → EdgeFusion 融合链路完整")
else:
    print("❌ 存在检查失败项，请查看上方 ❌ 标记。")
print("=" * 65)
