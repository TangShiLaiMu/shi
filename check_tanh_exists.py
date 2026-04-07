#!/usr/bin/env python3
"""
检查Tanh激活函数是否已添加
"""
print("="*80)
print("🔍 检查Tanh激活函数是否已添加到代码中")
print("="*80)
print()

# 读取Filter.py文件
with open('ultralytics/nn/modules/network/Filter.py', 'r') as f:
    content = f.read()
    lines = content.split('\n')

# 查找tanh
tanh_found = False
tanh_line = 0

for i, line in enumerate(lines, 1):
    if 'torch.tanh(xi)' in line or 'torch.tanh( xi )' in line:
        tanh_found = True
        tanh_line = i
        print(f"✅ 找到Tanh激活函数！")
        print(f"   位置: Filter.py 第{i}行")
        print()
        print(f"   上下文代码:")
        # 显示前后3行
        start = max(0, i-4)
        end = min(len(lines), i+3)
        for j in range(start, end):
            marker = "→ " if j == i-1 else "  "
            print(f"   {marker}{j+1:3d} | {lines[j]}")
        break

print()

if tanh_found:
    print("="*80)
    print("✅ Tanh激活函数已正确添加！")
    print("="*80)
    print()
    print("🎯 修复说明:")
    print("  作用: 将FTInfer输出约束到 [-1, 1] 范围")
    print("  原因: 真实轮廓数据是归一化的 [-0.3, 0.3]")
    print("  效果: 预测值与目标值在同一数值范围，可以正常学习")
    print()
    print("🚀 下一步: 开始训练验证")
    print("  cd /root/autodl-tmp/ultralytics-main")
    print("  python test_training_1epoch.py")
else:
    print("="*80)
    print("❌ 未找到Tanh激活函数！")
    print("="*80)
    print()
    print("需要添加以下代码到 Filter.py 第149行:")
    print()
    print("```python")
    print("# 重排为 [bs, na, ft_length, ny, nx] → [bs, na, ny, nx, ft_length]")
    print("xi = xi.view(bs, self.na, self.ft_length, ny, nx).permute(0, 1, 3, 4, 2).contiguous()")
    print()
    print("# 🔧 关键修复：应用Tanh激活约束输出到[-1, 1]范围")
    print("xi = torch.tanh(xi)  # ← 添加这一行！")
    print()
    print("# 保存原始预测（训练用）")
    print("raw_preds.append(xi)")
    print("```")

print()
print("="*80)





