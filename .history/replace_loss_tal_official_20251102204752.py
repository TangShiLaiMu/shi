#!/usr/bin/env python3
"""
替换loss.py和tal.py为官方版本，并修复tasks.py支持双检测头
"""
import os
import shutil
from pathlib import Path

def main():
    print("=" * 80)
    print("🔄 替换loss.py和tal.py为官方版本")
    print("=" * 80)
    
    # 路径设置
    current_repo = Path("/root/autodl-tmp/ultralytics-main")
    official_repo = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")
    
    # 检查路径
    if not official_repo.exists():
        print(f"❌ 官方版本路径不存在: {official_repo}")
        return
    
    print(f"✅ 找到官方版本: {official_repo}")
    
    # 文件路径
    files_to_replace = [
        "ultralytics/utils/tal.py",
        "ultralytics/utils/loss.py"
    ]
    
    # 备份和替换
    for file_rel in files_to_replace:
        current_file = current_repo / file_rel
        official_file = official_repo / file_rel
        backup_file = current_repo / f"{file_rel}.backup"
        
        if not official_file.exists():
            print(f"❌ 官方文件不存在: {official_file}")
            continue
        
        # 备份当前文件
        if current_file.exists():
            shutil.copy2(current_file, backup_file)
            print(f"📦 备份: {file_rel} -> {file_rel}.backup")
        
        # 替换为官方版本
        shutil.copy2(official_file, current_file)
        print(f"✅ 替换: {file_rel}")
    
    print("\n" + "=" * 80)
    print("🔧 修复tasks.py支持双检测头")
    print("=" * 80)
    
    # 修复tasks.py
    tasks_file = current_repo / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已经有双检测头的修复
    if "# 🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
    else:
        print("⚠️  tasks.py 需要手动添加双检测头修复")
        print("\n请确保 tasks.py 的 loss() 方法包含以下逻辑：")
        print("""
def loss(self, batch, preds=None):
    if not hasattr(self, 'criterion'):
        self.criterion = self.init_criterion()
    
    # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer)，只使用前3个(Detect)计算loss
    if isinstance(preds, (list, tuple)) and len(preds) == 6:
        preds = preds[:3]
    
    return self.criterion(preds, batch)
""")
    
    print("\n" + "=" * 80)
    print("✅ 替换完成！")
    print("=" * 80)
    print("\n下一步：")
    print("1. 检查 tasks.py 是否包含双检测头修复")
    print("2. 删除 labels.cache 文件")
    print("3. 运行训练脚本测试")
    print("\n命令示例：")
    print(f"  rm -f {current_repo}/datasets/*.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache")
    print(f"  python train_yolov8n_pure_fixed.py")

if __name__ == "__main__":
    main()

"""
替换loss.py和tal.py为官方版本，并修复tasks.py支持双检测头
"""
import os
import shutil
from pathlib import Path

def main():
    print("=" * 80)
    print("🔄 替换loss.py和tal.py为官方版本")
    print("=" * 80)
    
    # 路径设置
    current_repo = Path("/root/autodl-tmp/ultralytics-main")
    official_repo = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")
    
    # 检查路径
    if not official_repo.exists():
        print(f"❌ 官方版本路径不存在: {official_repo}")
        return
    
    print(f"✅ 找到官方版本: {official_repo}")
    
    # 文件路径
    files_to_replace = [
        "ultralytics/utils/tal.py",
        "ultralytics/utils/loss.py"
    ]
    
    # 备份和替换
    for file_rel in files_to_replace:
        current_file = current_repo / file_rel
        official_file = official_repo / file_rel
        backup_file = current_repo / f"{file_rel}.backup"
        
        if not official_file.exists():
            print(f"❌ 官方文件不存在: {official_file}")
            continue
        
        # 备份当前文件
        if current_file.exists():
            shutil.copy2(current_file, backup_file)
            print(f"📦 备份: {file_rel} -> {file_rel}.backup")
        
        # 替换为官方版本
        shutil.copy2(official_file, current_file)
        print(f"✅ 替换: {file_rel}")
    
    print("\n" + "=" * 80)
    print("🔧 修复tasks.py支持双检测头")
    print("=" * 80)
    
    # 修复tasks.py
    tasks_file = current_repo / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已经有双检测头的修复
    if "# 🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
    else:
        print("⚠️  tasks.py 需要手动添加双检测头修复")
        print("\n请确保 tasks.py 的 loss() 方法包含以下逻辑：")
        print("""
def loss(self, batch, preds=None):
    if not hasattr(self, 'criterion'):
        self.criterion = self.init_criterion()
    
    # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer)，只使用前3个(Detect)计算loss
    if isinstance(preds, (list, tuple)) and len(preds) == 6:
        preds = preds[:3]
    
    return self.criterion(preds, batch)
""")
    
    print("\n" + "=" * 80)
    print("✅ 替换完成！")
    print("=" * 80)
    print("\n下一步：")
    print("1. 检查 tasks.py 是否包含双检测头修复")
    print("2. 删除 labels.cache 文件")
    print("3. 运行训练脚本测试")
    print("\n命令示例：")
    print(f"  rm -f {current_repo}/datasets/*.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache")
    print(f"  python train_yolov8n_pure_fixed.py")

if __name__ == "__main__":
    main()

"""
替换loss.py和tal.py为官方版本，并修复tasks.py支持双检测头
"""
import os
import shutil
from pathlib import Path

def main():
    print("=" * 80)
    print("🔄 替换loss.py和tal.py为官方版本")
    print("=" * 80)
    
    # 路径设置
    current_repo = Path("/root/autodl-tmp/ultralytics-main")
    official_repo = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")
    
    # 检查路径
    if not official_repo.exists():
        print(f"❌ 官方版本路径不存在: {official_repo}")
        return
    
    print(f"✅ 找到官方版本: {official_repo}")
    
    # 文件路径
    files_to_replace = [
        "ultralytics/utils/tal.py",
        "ultralytics/utils/loss.py"
    ]
    
    # 备份和替换
    for file_rel in files_to_replace:
        current_file = current_repo / file_rel
        official_file = official_repo / file_rel
        backup_file = current_repo / f"{file_rel}.backup"
        
        if not official_file.exists():
            print(f"❌ 官方文件不存在: {official_file}")
            continue
        
        # 备份当前文件
        if current_file.exists():
            shutil.copy2(current_file, backup_file)
            print(f"📦 备份: {file_rel} -> {file_rel}.backup")
        
        # 替换为官方版本
        shutil.copy2(official_file, current_file)
        print(f"✅ 替换: {file_rel}")
    
    print("\n" + "=" * 80)
    print("🔧 修复tasks.py支持双检测头")
    print("=" * 80)
    
    # 修复tasks.py
    tasks_file = current_repo / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查是否已经有双检测头的修复
    if "# 🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
    else:
        print("⚠️  tasks.py 需要手动添加双检测头修复")
        print("\n请确保 tasks.py 的 loss() 方法包含以下逻辑：")
        print("""
def loss(self, batch, preds=None):
    if not hasattr(self, 'criterion'):
        self.criterion = self.init_criterion()
    
    # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer)，只使用前3个(Detect)计算loss
    if isinstance(preds, (list, tuple)) and len(preds) == 6:
        preds = preds[:3]
    
    return self.criterion(preds, batch)
""")
    
    print("\n" + "=" * 80)
    print("✅ 替换完成！")
    print("=" * 80)
    print("\n下一步：")
    print("1. 检查 tasks.py 是否包含双检测头修复")
    print("2. 删除 labels.cache 文件")
    print("3. 运行训练脚本测试")
    print("\n命令示例：")
    print(f"  rm -f {current_repo}/datasets/*.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/train/labels.cache")
    print(f"  rm -f /root/autodl-tmp/calibration_dataset/valid/labels.cache")
    print(f"  python train_yolov8n_pure_fixed.py")

if __name__ == "__main__":
    main()

