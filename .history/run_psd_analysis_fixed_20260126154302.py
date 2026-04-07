#!/usr/bin/env python3
"""
快速运行PSD分析（自动修复路径问题）
"""

import sys
from pathlib import Path

# 尝试多个可能的路径
POSSIBLE_PATHS = [
    "/root/autodl-tmp/calibration_dataset/train",
    "../calibration_dataset/train",
    "calibration_dataset/train",
    "../../calibration_dataset/train",
]

print("="*80)
print("🌟 Fourier PSD 统计分析 - 路径自动检测")
print("="*80)

# 检测路径
found_path = None
for path in POSSIBLE_PATHS:
    labels_path = Path(path) / "labels"
    if labels_path.exists() and labels_path.is_dir():
        # 检查是否有.ft文件
        ft_files = list(labels_path.glob("*.ft"))
        if len(ft_files) > 0:
            found_path = path
            print(f"\n✅ 找到数据集: {path}")
            print(f"   - 绝对路径: {labels_path.absolute()}")
            print(f"   - .ft文件数: {len(ft_files)}")
            break

if found_path is None:
    print("\n❌ 未找到有效的数据集路径！")
    print(f"\n当前工作目录: {Path.cwd()}")
    print(f"\n检查过的路径:")
    for path in POSSIBLE_PATHS:
        labels_path = Path(path) / "labels"
        print(f"  - {labels_path.absolute()}: {'存在' if labels_path.exists() else '不存在'}")
    
    print("\n请手动输入路径:")
    user_input = input("数据集路径（到train目录，直接回车退出）: ").strip()
    
    if not user_input:
        print("退出")
        sys.exit(1)
    
    found_path = user_input
    labels_path = Path(found_path) / "labels"
    if not labels_path.exists():
        print(f"❌ 路径无效: {labels_path.absolute()}")
        sys.exit(1)
    
    print(f"✅ 使用路径: {found_path}")

# 动态修改compute_class_psd_statistics的DATA_PATH
print("\n" + "="*80)
print("🚀 启动PSD分析...")
print("="*80)

import compute_class_psd_statistics as psd_script

# 修改DATA_PATH
psd_script.DATA_PATH = found_path
print(f"\n设置DATA_PATH = {found_path}")

# 运行分析
psd_script.main()

