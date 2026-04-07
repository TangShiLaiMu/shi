#!/usr/bin/env python3
"""
在替换loss.py和tal.py后，修复tasks.py以支持双检测头
"""
from pathlib import Path

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
TASKS_FILE = WORK_DIR / "ultralytics/nn/tasks.py"

def fix_tasks_py():
    """修复tasks.py的DetectionModel.loss()方法以支持双检测头"""
    
    print("🔧 修复 tasks.py 支持双检测头...")
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找DetectionModel的loss方法中的关键位置
    # 我们需要在 raw_preds_for_loss 确定后，传递给criterion之前，添加双检测头过滤
    
    # 目标代码段：在 line 724 之前插入双检测头过滤
    target_before = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
    
    dual_head_fix = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            print("⚠️  检测到6个输出(双检测头)，只使用前3个(Detect头)计算loss")
            raw_preds_for_loss = raw_preds_for_loss[:3]
        
"""
    
    # 检查是否已经包含修复
    if "🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
        return
    
    # 插入修复代码
    if target_before in content:
        content = content.replace(target_before, dual_head_fix + target_before)
        
        # 备份
        backup_file = TASKS_FILE.parent / "tasks.py.backup"
        with open(backup_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入修复后的内容
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 修复完成")
    else:
        print("❌ 未找到预期的代码位置，请手动修复")
        print(f"   请在 {TASKS_FILE} 的 DetectionModel.loss() 方法中")
        print("   在传递给 self.criterion 之前添加：")
        print(dual_head_fix)

if __name__ == "__main__":
    print("=" * 80)
    print("🔧 修复 tasks.py 支持双检测头")
    print("=" * 80)
    print()
    
    fix_tasks_py()
    
    print()
    print("=" * 80)
    print("✅ 修复完成！")
    print("=" * 80)

"""
在替换loss.py和tal.py后，修复tasks.py以支持双检测头
"""
from pathlib import Path

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
TASKS_FILE = WORK_DIR / "ultralytics/nn/tasks.py"

def fix_tasks_py():
    """修复tasks.py的DetectionModel.loss()方法以支持双检测头"""
    
    print("🔧 修复 tasks.py 支持双检测头...")
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找DetectionModel的loss方法中的关键位置
    # 我们需要在 raw_preds_for_loss 确定后，传递给criterion之前，添加双检测头过滤
    
    # 目标代码段：在 line 724 之前插入双检测头过滤
    target_before = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
    
    dual_head_fix = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            print("⚠️  检测到6个输出(双检测头)，只使用前3个(Detect头)计算loss")
            raw_preds_for_loss = raw_preds_for_loss[:3]
        
"""
    
    # 检查是否已经包含修复
    if "🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
        return
    
    # 插入修复代码
    if target_before in content:
        content = content.replace(target_before, dual_head_fix + target_before)
        
        # 备份
        backup_file = TASKS_FILE.parent / "tasks.py.backup"
        with open(backup_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入修复后的内容
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 修复完成")
    else:
        print("❌ 未找到预期的代码位置，请手动修复")
        print(f"   请在 {TASKS_FILE} 的 DetectionModel.loss() 方法中")
        print("   在传递给 self.criterion 之前添加：")
        print(dual_head_fix)

if __name__ == "__main__":
    print("=" * 80)
    print("🔧 修复 tasks.py 支持双检测头")
    print("=" * 80)
    print()
    
    fix_tasks_py()
    
    print()
    print("=" * 80)
    print("✅ 修复完成！")
    print("=" * 80)

"""
在替换loss.py和tal.py后，修复tasks.py以支持双检测头
"""
from pathlib import Path

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
TASKS_FILE = WORK_DIR / "ultralytics/nn/tasks.py"

def fix_tasks_py():
    """修复tasks.py的DetectionModel.loss()方法以支持双检测头"""
    
    print("🔧 修复 tasks.py 支持双检测头...")
    
    with open(TASKS_FILE, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找DetectionModel的loss方法中的关键位置
    # 我们需要在 raw_preds_for_loss 确定后，传递给criterion之前，添加双检测头过滤
    
    # 目标代码段：在 line 724 之前插入双检测头过滤
    target_before = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
    
    dual_head_fix = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            print("⚠️  检测到6个输出(双检测头)，只使用前3个(Detect头)计算loss")
            raw_preds_for_loss = raw_preds_for_loss[:3]
        
"""
    
    # 检查是否已经包含修复
    if "🔧 双检测头修复" in content:
        print("✅ tasks.py 已经包含双检测头修复")
        return
    
    # 插入修复代码
    if target_before in content:
        content = content.replace(target_before, dual_head_fix + target_before)
        
        # 备份
        backup_file = TASKS_FILE.parent / "tasks.py.backup"
        with open(backup_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入修复后的内容
        with open(TASKS_FILE, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 修复完成")
    else:
        print("❌ 未找到预期的代码位置，请手动修复")
        print(f"   请在 {TASKS_FILE} 的 DetectionModel.loss() 方法中")
        print("   在传递给 self.criterion 之前添加：")
        print(dual_head_fix)

if __name__ == "__main__":
    print("=" * 80)
    print("🔧 修复 tasks.py 支持双检测头")
    print("=" * 80)
    print()
    
    fix_tasks_py()
    
    print()
    print("=" * 80)
    print("✅ 修复完成！")
    print("=" * 80)

