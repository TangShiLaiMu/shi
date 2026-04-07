#!/usr/bin/env python3
"""
简化版：仅替换loss.py和tal.py为官方版本
"""
import shutil
from pathlib import Path

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def replace_file(filename):
    """替换单个文件"""
    src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
    dst = WORK_DIR / "ultralytics" / "utils" / filename
    backup = dst.parent / f"{filename}.backup"
    
    # 备份
    if dst.exists():
        shutil.copy2(dst, backup)
        print(f"✅ 备份: {filename} -> {filename}.backup")
    
    # 替换
    shutil.copy2(src, dst)
    print(f"✅ 替换: {filename}")

if __name__ == "__main__":
    print("🔄 替换loss.py和tal.py为官方版本\n")
    
    replace_file("loss.py")
    replace_file("tal.py")
    
    print("\n✅ 替换完成！")
    print("\n⚠️  重要提醒：")
    print("1. 删除缓存: rm -f datasets/*.cache /root/autodl-tmp/calibration_dataset/**/labels.cache")
    print("2. 检查tasks.py的双检测头修复是否还在")
    print("3. 运行训练测试")

"""
简化版：仅替换loss.py和tal.py为官方版本
"""
import shutil
from pathlib import Path

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def replace_file(filename):
    """替换单个文件"""
    src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
    dst = WORK_DIR / "ultralytics" / "utils" / filename
    backup = dst.parent / f"{filename}.backup"
    
    # 备份
    if dst.exists():
        shutil.copy2(dst, backup)
        print(f"✅ 备份: {filename} -> {filename}.backup")
    
    # 替换
    shutil.copy2(src, dst)
    print(f"✅ 替换: {filename}")

if __name__ == "__main__":
    print("🔄 替换loss.py和tal.py为官方版本\n")
    
    replace_file("loss.py")
    replace_file("tal.py")
    
    print("\n✅ 替换完成！")
    print("\n⚠️  重要提醒：")
    print("1. 删除缓存: rm -f datasets/*.cache /root/autodl-tmp/calibration_dataset/**/labels.cache")
    print("2. 检查tasks.py的双检测头修复是否还在")
    print("3. 运行训练测试")

"""
简化版：仅替换loss.py和tal.py为官方版本
"""
import shutil
from pathlib import Path

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def replace_file(filename):
    """替换单个文件"""
    src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
    dst = WORK_DIR / "ultralytics" / "utils" / filename
    backup = dst.parent / f"{filename}.backup"
    
    # 备份
    if dst.exists():
        shutil.copy2(dst, backup)
        print(f"✅ 备份: {filename} -> {filename}.backup")
    
    # 替换
    shutil.copy2(src, dst)
    print(f"✅ 替换: {filename}")

if __name__ == "__main__":
    print("🔄 替换loss.py和tal.py为官方版本\n")
    
    replace_file("loss.py")
    replace_file("tal.py")
    
    print("\n✅ 替换完成！")
    print("\n⚠️  重要提醒：")
    print("1. 删除缓存: rm -f datasets/*.cache /root/autodl-tmp/calibration_dataset/**/labels.cache")
    print("2. 检查tasks.py的双检测头修复是否还在")
    print("3. 运行训练测试")

