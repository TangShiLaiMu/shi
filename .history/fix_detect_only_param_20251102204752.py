#!/usr/bin/env python3
"""
快速修复: 移除 tasks.py 中的 detect_only=True 参数
该参数与官方版本的 v8DetectionLoss 不兼容
"""
from pathlib import Path

TASKS_FILE = Path("/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py")

def main():
    print("=" * 80)
    print("🔧 快速修复: 移除 detect_only=True 参数")
    print("=" * 80)
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修复
    old = "v8DetectionLoss(self, detect_only=True)"
    new = "v8DetectionLoss(self)"
    
    if old in content:
        content = content.replace(old, new)
        
        # 备份
        backup = TASKS_FILE.parent / "tasks.py.before_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ 修复完成！已移除 detect_only=True 参数")
        print(f"✅ 备份保存在: {backup}")
    else:
        print("ℹ️  未找到需要修复的代码（可能已经修复）")
    
    print("\n" + "=" * 80)
    print("下一步: 重新运行训练脚本")
    print("  python train_yolov8n_pure_fixed.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
快速修复: 移除 tasks.py 中的 detect_only=True 参数
该参数与官方版本的 v8DetectionLoss 不兼容
"""
from pathlib import Path

TASKS_FILE = Path("/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py")

def main():
    print("=" * 80)
    print("🔧 快速修复: 移除 detect_only=True 参数")
    print("=" * 80)
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修复
    old = "v8DetectionLoss(self, detect_only=True)"
    new = "v8DetectionLoss(self)"
    
    if old in content:
        content = content.replace(old, new)
        
        # 备份
        backup = TASKS_FILE.parent / "tasks.py.before_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ 修复完成！已移除 detect_only=True 参数")
        print(f"✅ 备份保存在: {backup}")
    else:
        print("ℹ️  未找到需要修复的代码（可能已经修复）")
    
    print("\n" + "=" * 80)
    print("下一步: 重新运行训练脚本")
    print("  python train_yolov8n_pure_fixed.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

"""
快速修复: 移除 tasks.py 中的 detect_only=True 参数
该参数与官方版本的 v8DetectionLoss 不兼容
"""
from pathlib import Path

TASKS_FILE = Path("/root/autodl-tmp/ultralytics-main/ultralytics/nn/tasks.py")

def main():
    print("=" * 80)
    print("🔧 快速修复: 移除 detect_only=True 参数")
    print("=" * 80)
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 修复
    old = "v8DetectionLoss(self, detect_only=True)"
    new = "v8DetectionLoss(self)"
    
    if old in content:
        content = content.replace(old, new)
        
        # 备份
        backup = TASKS_FILE.parent / "tasks.py.before_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ 修复完成！已移除 detect_only=True 参数")
        print(f"✅ 备份保存在: {backup}")
    else:
        print("ℹ️  未找到需要修复的代码（可能已经修复）")
    
    print("\n" + "=" * 80)
    print("下一步: 重新运行训练脚本")
    print("  python train_yolov8n_pure_fixed.py")
    print("=" * 80)

if __name__ == "__main__":
    main()

