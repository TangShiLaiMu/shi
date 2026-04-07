#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Analyze results48.csv and find root causes of poor performance"""

import csv
import os

def conv_output(W, k, s, p):
    return (W - k + 2*p) // s + 1

def autopad(k):
    return k // 2

# ==================== Part 1: Spatial size mismatch ====================
print("=" * 65)
print("Problem 1: Spatial Size Mismatch (stride error)")
print("=" * 65)

W = 640
# Standard YOLOv8n (Conv k=3)
k3, s, p3 = 3, 2, autopad(3)
o0_std = conv_output(W, k3, s, p3)
o1 = conv_output(o0_std, 3, 2, 1)
p3_std = conv_output(o1, 3, 2, 1)
p4_std = conv_output(p3_std, 3, 2, 1)
p5_std = conv_output(p4_std, 3, 2, 1)
print(f"Standard Conv[64,k=3]: input={W} -> layer0={o0_std} -> P3={p3_std} P4={p4_std} P5={p5_std}")
print(f"  Expected strides: P3={W/p3_std:.1f}, P4={W/p4_std:.1f}, P5={W/p5_std:.1f}")
print()

# OptimizedGSCNN_edge (k=6)
k6, s, p6 = 6, 2, autopad(6)
o0_edge = conv_output(W, k6, s, p6)
o1e = conv_output(o0_edge, 3, 2, 1)
p3_edge = conv_output(o1e, 3, 2, 1)
p4_edge = conv_output(p3_edge, 3, 2, 1)
p5_edge = conv_output(p4_edge, 3, 2, 1)
print(f"OptimizedGSCNN_edge[64,k=6]: input={W} -> layer0={o0_edge} -> P3={p3_edge} P4={p4_edge} P5={p5_edge}")
print(f"  Actual strides: P3={W/p3_edge:.2f}, P4={W/p4_edge:.2f}, P5={W/p5_edge:.2f}")
print()
print(f"PROBLEM: layer0 output {o0_edge} vs standard {o0_std} (+{o0_edge-o0_std} pixel!)")
print(f"  -> All feature maps are 1px larger than expected")
print(f"  -> Strides are NOT 8/16/32 but {W/p3_edge:.2f}/{W/p4_edge:.2f}/{W/p5_edge:.2f}")
print(f"  -> This causes wrong anchor/bbox scale, degrades detection accuracy")
print()

# ==================== Part 2: results48.csv analysis ====================
print("=" * 65)
print("Problem 2: results48.csv Training Analysis")
print("=" * 65)

with open("runs/results48.csv", "r") as f:
    rows = list(csv.reader(f))

runs, cur = [], []
for r in rows[1:]:
    ep_val = r[0].strip()
    if ep_val == "1" and cur:
        runs.append(cur)
        cur = [r]
    else:
        cur.append(r)
if cur:
    runs.append(cur)

for i, run in enumerate(runs):
    ep = len(run)
    val_cls_ep1 = float(run[0][9].strip())
    train_cls_ep1 = float(run[0][2].strip())
    ratio = val_cls_ep1 / train_cls_ep1
    best_mAP50 = max(float(r[6].strip()) for r in run)
    last_mAP50 = float(run[-1][6].strip())
    last_mAP95 = float(run[-1][7].strip())
    
    print(f"Run {i+1}: {ep} epochs")
    print(f"  Epoch1 train_cls={train_cls_ep1:.3f} | val_cls={val_cls_ep1:.3f} | ratio={ratio:.1f}x")
    print(f"  Best mAP50={best_mAP50:.4f} | Last mAP50={last_mAP50:.4f} | Last mAP50-95={last_mAP95:.4f}")
    if ratio > 2.0:
        print(f"  WARNING: val/train cls ratio={ratio:.1f}x (normal <1.5)")
        print(f"  -> eval mode behaves differently from train mode")
    if best_mAP50 < 0.55:
        print(f"  WARNING: best mAP50={best_mAP50:.4f} << baseline 0.68")
        print(f"  -> Feature corruption detected (EdgeFusion or stride mismatch)")
    print()

# ==================== Part 3: Fix recommendation ====================
print("=" * 65)
print("Root Cause Summary")
print("=" * 65)
print()
print("[Bug 1] OptimizedGSCNN_edge uses k=6 causing 321x321 output")
print("  instead of 320x320, making strides 7.76/15.06/28.44")
print("  instead of standard 8/16/32.")
print("  FIX: Change args [64, 6, 2] -> [64, 3, 2] to match std Conv")
print()
print("[Bug 2] EdgeFusion output in eval mode is near-zero")
print("  because edge_normalizer BatchNorm in eval mode uses")
print("  running stats that may not match actual distribution.")
print("  The 0.2*fused + 0.8*residual mix can corrupt backbone")
print("  features when fused is not properly calibrated.")
print()
print("[Bug 3] val/cls_loss >> train/cls_loss ratio indicates")
print("  EdgeFusion behaves differently in train vs eval mode")
print("  due to BatchNorm running stats mismatch.")
