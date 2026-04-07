"""
全面诊断：数据、参数、配置
"""
import os
import sys

print("=" * 80)
print("🔍 全面诊断系统")
print("=" * 80)

# 切换到项目目录
os.chdir("/root/autodl-tmp/ultralytics-main")

print("\n1️⃣  检查TaskAlignedAssigner参数...")
print("=" * 80)
try:
    exec(open("check_assigner_params.py").read())
except Exception as e:
    print(f"❌ 失败: {e}")

print("\n\n2️⃣  检查数据集质量...")
print("=" * 80)
try:
    exec(open("check_dataset.py").read())
except Exception as e:
    print(f"❌ 失败: {e}")

print("\n\n3️⃣  检查loss.py文件...")
print("=" * 80)
try:
    with open("ultralytics/utils/loss.py") as f:
        lines = f.readlines()
    
    # 查找TaskAlignedAssigner相关行
    for i, line in enumerate(lines[190:200], start=191):
        if 'TaskAlignedAssigner' in line or 'topk' in line or 'beta' in line:
            print(f"  第{i}行: {line.rstrip()}")
    
    print("\n预期应该看到:")
    print("  TaskAlignedAssigner(topk=20, num_classes=self.nc, alpha=0.5, beta=2.5)")
    
except Exception as e:
    print(f"❌ 失败: {e}")

print("\n\n" + "=" * 80)
print("📋 诊断完成！")
print("=" * 80)

