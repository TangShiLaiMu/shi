#!/usr/bin/env python3
"""
完整诊断和修复脚本
检查所有可能导致 Instances 低的问题
"""
import hashlib
from pathlib import Path
import shutil

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def compute_file_hash(file_path):
    """计算文件的MD5哈希"""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def check_file_versions():
    """检查关键文件是否为官方版本"""
    print("=" * 80)
    print("🔍 步骤1: 检查文件版本")
    print("=" * 80)
    
    files_to_check = [
        "ultralytics/utils/loss.py",
        "ultralytics/utils/tal.py",
    ]
    
    all_official = True
    
    for file_rel in files_to_check:
        current_file = WORK_DIR / file_rel
        official_file = OFFICIAL_DIR / file_rel
        
        if not official_file.exists():
            print(f"⚠️  官方文件不存在: {official_file}")
            continue
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {file_rel} - 官方版本")
        else:
            print(f"❌ {file_rel} - 已被修改（需要替换）")
            all_official = False
    
    return all_official

def check_tal_modifications():
    """检查 tal.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤2: 检查 tal.py 中的修改")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查是否有 gt_(-32.0) 这样的过度放宽
    if "gt_(-32" in content or "gt_(-16" in content:
        issues.append("发现 gt_() 被修改为负数（过度放宽正样本选择）")
    
    # 检查 select_candidates_in_gts 函数
    if "def select_candidates_in_gts" in content:
        # 提取这个函数
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 检查接下来的10行
                func_snippet = '\n'.join(lines[i:min(i+15, len(lines))])
                print("\nselect_candidates_in_gts 函数片段:")
                print("-" * 40)
                print(func_snippet[:500])
                print("-" * 40)
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ tal.py 没有发现明显的修改")
        return True

def check_loss_modifications():
    """检查 loss.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤3: 检查 loss.py 中的修改")
    print("=" * 80)
    
    loss_file = WORK_DIR / "ultralytics/utils/loss.py"
    
    with open(loss_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查 TaskAlignedAssigner 的参数
    if "TaskAlignedAssigner" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "self.assigner = TaskAlignedAssigner" in line:
                print("\nTaskAlignedAssigner 初始化:")
                print("-" * 40)
                print(line)
                print("-" * 40)
                
                # 检查参数
                if "topk=100" in line or "alpha=0.1" in line or "beta=2.0" in line:
                    issues.append("TaskAlignedAssigner 参数被修改（可能导致正负样本分配异常）")
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ loss.py 没有发现明显的修改")
        return True

def replace_with_official():
    """强制替换为官方版本"""
    print("\n" + "=" * 80)
    print("🔧 步骤4: 强制替换为官方版本")
    print("=" * 80)
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.modified_backup"
        
        # 备份修改过的版本
        shutil.copy2(dst, backup)
        print(f"📦 备份: {filename} -> {filename}.modified_backup")
        
        # 替换为官方版本
        shutil.copy2(src, dst)
        print(f"✅ 替换: {filename}")
    
    # 验证
    print("\n验证替换结果:")
    for filename in files:
        current_file = WORK_DIR / "ultralytics" / "utils" / filename
        official_file = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {filename} - 已成功替换为官方版本")
        else:
            print(f"❌ {filename} - 替换失败！")

def fix_tasks_py():
    """修复 tasks.py"""
    print("\n" + "=" * 80)
    print("🔧 步骤5: 修复 tasks.py")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    modified = False
    
    # 1. 移除 detect_only=True
    if "detect_only=True" in content:
        content = content.replace("v8DetectionLoss(self, detect_only=True)", "v8DetectionLoss(self)")
        print("✅ 移除 detect_only=True 参数")
        modified = True
    
    # 2. 确保有双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        print("⚠️  缺少双检测头过滤逻辑，需要添加")
        # 这里不自动添加，因为需要找到正确的位置
    else:
        print("✅ 双检测头过滤逻辑已存在")
    
    if modified:
        # 备份
        backup = tasks_file.parent / "tasks.py.before_complete_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 已修复")

def clean_cache():
    """清理所有缓存"""
    print("\n" + "=" * 80)
    print("🧹 步骤6: 清理缓存文件")
    print("=" * 80)
    
    import glob
    
    cache_patterns = [
        "/root/autodl-tmp/calibration_dataset/train/labels.cache",
        "/root/autodl-tmp/calibration_dataset/valid/labels.cache",
        "/root/autodl-tmp/ultralytics-main/datasets/*.cache",
    ]
    
    for pattern in cache_patterns:
        if '*' in pattern:
            for cache_file in glob.glob(pattern):
                Path(cache_file).unlink(missing_ok=True)
                print(f"✅ 删除: {cache_file}")
        else:
            cache_file = Path(pattern)
            cache_file.unlink(missing_ok=True)
            if not cache_file.exists():
                print(f"✅ 删除: {pattern}")

def verify_official_tal():
    """验证官方 tal.py 的关键函数"""
    print("\n" + "=" * 80)
    print("🔍 步骤7: 验证官方 tal.py 的关键逻辑")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查 select_candidates_in_gts 的正确实现
    print("\n查找 select_candidates_in_gts 函数...")
    
    if "def select_candidates_in_gts" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 显示函数实现
                func_lines = []
                indent_level = len(line) - len(line.lstrip())
                
                for j in range(i, min(i+20, len(lines))):
                    current_line = lines[j]
                    if j > i and current_line.strip() and not current_line.startswith(' ' * (indent_level + 1)) and current_line[0] != ' ':
                        break
                    func_lines.append(f"{j+1:4d}: {current_line}")
                
                print("\n" + "\n".join(func_lines))
                
                # 检查关键行
                func_text = '\n'.join([lines[k] for k in range(i, min(i+20, len(lines)))])
                
                if ".gt_(0.01)" in func_text or ".gt_(1e-9)" in func_text:
                    print("\n✅ 使用官方的正样本选择逻辑（gt_(0.01) 或 gt_(1e-9)）")
                    return True
                elif "gt_(-32" in func_text or "gt_(-16" in func_text:
                    print("\n❌ 仍在使用修改过的逻辑（负数阈值）")
                    return False
                else:
                    print("\n⚠️  无法确定正样本选择逻辑")
                    return None
    
    return None

def main():
    print("=" * 80)
    print("🚀 完整诊断和修复")
    print("=" * 80)
    print("\n问题症状: Instances 很低（1-6），应该在 100-300")
    print("原因分析: loss.py 或 tal.py 可能仍然被修改过")
    print("\n" + "=" * 80)
    
    # 执行诊断
    is_official = check_file_versions()
    tal_ok = check_tal_modifications()
    loss_ok = check_loss_modifications()
    
    # 如果不是官方版本，强制替换
    if not is_official or not tal_ok or not loss_ok:
        print("\n" + "=" * 80)
        print("⚠️  检测到文件被修改，将强制替换为官方版本")
        print("=" * 80)
        
        input("\n按 Enter 继续替换，或 Ctrl+C 取消...")
        
        replace_with_official()
        fix_tasks_py()
        clean_cache()
        
        # 再次验证
        print("\n" + "=" * 80)
        print("📋 替换后验证")
        print("=" * 80)
        
        verify_official_tal()
        check_file_versions()
    else:
        print("\n" + "=" * 80)
        print("✅ 所有文件都是官方版本")
        print("=" * 80)
        
        # 但仍然清理缓存
        clean_cache()
    
    print("\n" + "=" * 80)
    print("✅ 诊断和修复完成！")
    print("=" * 80)
    print("\n下一步:")
    print("  1. 重新运行训练: python train_yolov8n_pure_fixed.py")
    print("  2. 检查 Instances 是否在 100-300 之间")
    print("  3. 如果仍然很低，可能是数据集问题")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

"""
完整诊断和修复脚本
检查所有可能导致 Instances 低的问题
"""
import hashlib
from pathlib import Path
import shutil

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def compute_file_hash(file_path):
    """计算文件的MD5哈希"""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def check_file_versions():
    """检查关键文件是否为官方版本"""
    print("=" * 80)
    print("🔍 步骤1: 检查文件版本")
    print("=" * 80)
    
    files_to_check = [
        "ultralytics/utils/loss.py",
        "ultralytics/utils/tal.py",
    ]
    
    all_official = True
    
    for file_rel in files_to_check:
        current_file = WORK_DIR / file_rel
        official_file = OFFICIAL_DIR / file_rel
        
        if not official_file.exists():
            print(f"⚠️  官方文件不存在: {official_file}")
            continue
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {file_rel} - 官方版本")
        else:
            print(f"❌ {file_rel} - 已被修改（需要替换）")
            all_official = False
    
    return all_official

def check_tal_modifications():
    """检查 tal.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤2: 检查 tal.py 中的修改")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查是否有 gt_(-32.0) 这样的过度放宽
    if "gt_(-32" in content or "gt_(-16" in content:
        issues.append("发现 gt_() 被修改为负数（过度放宽正样本选择）")
    
    # 检查 select_candidates_in_gts 函数
    if "def select_candidates_in_gts" in content:
        # 提取这个函数
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 检查接下来的10行
                func_snippet = '\n'.join(lines[i:min(i+15, len(lines))])
                print("\nselect_candidates_in_gts 函数片段:")
                print("-" * 40)
                print(func_snippet[:500])
                print("-" * 40)
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ tal.py 没有发现明显的修改")
        return True

def check_loss_modifications():
    """检查 loss.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤3: 检查 loss.py 中的修改")
    print("=" * 80)
    
    loss_file = WORK_DIR / "ultralytics/utils/loss.py"
    
    with open(loss_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查 TaskAlignedAssigner 的参数
    if "TaskAlignedAssigner" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "self.assigner = TaskAlignedAssigner" in line:
                print("\nTaskAlignedAssigner 初始化:")
                print("-" * 40)
                print(line)
                print("-" * 40)
                
                # 检查参数
                if "topk=100" in line or "alpha=0.1" in line or "beta=2.0" in line:
                    issues.append("TaskAlignedAssigner 参数被修改（可能导致正负样本分配异常）")
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ loss.py 没有发现明显的修改")
        return True

def replace_with_official():
    """强制替换为官方版本"""
    print("\n" + "=" * 80)
    print("🔧 步骤4: 强制替换为官方版本")
    print("=" * 80)
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.modified_backup"
        
        # 备份修改过的版本
        shutil.copy2(dst, backup)
        print(f"📦 备份: {filename} -> {filename}.modified_backup")
        
        # 替换为官方版本
        shutil.copy2(src, dst)
        print(f"✅ 替换: {filename}")
    
    # 验证
    print("\n验证替换结果:")
    for filename in files:
        current_file = WORK_DIR / "ultralytics" / "utils" / filename
        official_file = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {filename} - 已成功替换为官方版本")
        else:
            print(f"❌ {filename} - 替换失败！")

def fix_tasks_py():
    """修复 tasks.py"""
    print("\n" + "=" * 80)
    print("🔧 步骤5: 修复 tasks.py")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    modified = False
    
    # 1. 移除 detect_only=True
    if "detect_only=True" in content:
        content = content.replace("v8DetectionLoss(self, detect_only=True)", "v8DetectionLoss(self)")
        print("✅ 移除 detect_only=True 参数")
        modified = True
    
    # 2. 确保有双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        print("⚠️  缺少双检测头过滤逻辑，需要添加")
        # 这里不自动添加，因为需要找到正确的位置
    else:
        print("✅ 双检测头过滤逻辑已存在")
    
    if modified:
        # 备份
        backup = tasks_file.parent / "tasks.py.before_complete_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 已修复")

def clean_cache():
    """清理所有缓存"""
    print("\n" + "=" * 80)
    print("🧹 步骤6: 清理缓存文件")
    print("=" * 80)
    
    import glob
    
    cache_patterns = [
        "/root/autodl-tmp/calibration_dataset/train/labels.cache",
        "/root/autodl-tmp/calibration_dataset/valid/labels.cache",
        "/root/autodl-tmp/ultralytics-main/datasets/*.cache",
    ]
    
    for pattern in cache_patterns:
        if '*' in pattern:
            for cache_file in glob.glob(pattern):
                Path(cache_file).unlink(missing_ok=True)
                print(f"✅ 删除: {cache_file}")
        else:
            cache_file = Path(pattern)
            cache_file.unlink(missing_ok=True)
            if not cache_file.exists():
                print(f"✅ 删除: {pattern}")

def verify_official_tal():
    """验证官方 tal.py 的关键函数"""
    print("\n" + "=" * 80)
    print("🔍 步骤7: 验证官方 tal.py 的关键逻辑")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查 select_candidates_in_gts 的正确实现
    print("\n查找 select_candidates_in_gts 函数...")
    
    if "def select_candidates_in_gts" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 显示函数实现
                func_lines = []
                indent_level = len(line) - len(line.lstrip())
                
                for j in range(i, min(i+20, len(lines))):
                    current_line = lines[j]
                    if j > i and current_line.strip() and not current_line.startswith(' ' * (indent_level + 1)) and current_line[0] != ' ':
                        break
                    func_lines.append(f"{j+1:4d}: {current_line}")
                
                print("\n" + "\n".join(func_lines))
                
                # 检查关键行
                func_text = '\n'.join([lines[k] for k in range(i, min(i+20, len(lines)))])
                
                if ".gt_(0.01)" in func_text or ".gt_(1e-9)" in func_text:
                    print("\n✅ 使用官方的正样本选择逻辑（gt_(0.01) 或 gt_(1e-9)）")
                    return True
                elif "gt_(-32" in func_text or "gt_(-16" in func_text:
                    print("\n❌ 仍在使用修改过的逻辑（负数阈值）")
                    return False
                else:
                    print("\n⚠️  无法确定正样本选择逻辑")
                    return None
    
    return None

def main():
    print("=" * 80)
    print("🚀 完整诊断和修复")
    print("=" * 80)
    print("\n问题症状: Instances 很低（1-6），应该在 100-300")
    print("原因分析: loss.py 或 tal.py 可能仍然被修改过")
    print("\n" + "=" * 80)
    
    # 执行诊断
    is_official = check_file_versions()
    tal_ok = check_tal_modifications()
    loss_ok = check_loss_modifications()
    
    # 如果不是官方版本，强制替换
    if not is_official or not tal_ok or not loss_ok:
        print("\n" + "=" * 80)
        print("⚠️  检测到文件被修改，将强制替换为官方版本")
        print("=" * 80)
        
        input("\n按 Enter 继续替换，或 Ctrl+C 取消...")
        
        replace_with_official()
        fix_tasks_py()
        clean_cache()
        
        # 再次验证
        print("\n" + "=" * 80)
        print("📋 替换后验证")
        print("=" * 80)
        
        verify_official_tal()
        check_file_versions()
    else:
        print("\n" + "=" * 80)
        print("✅ 所有文件都是官方版本")
        print("=" * 80)
        
        # 但仍然清理缓存
        clean_cache()
    
    print("\n" + "=" * 80)
    print("✅ 诊断和修复完成！")
    print("=" * 80)
    print("\n下一步:")
    print("  1. 重新运行训练: python train_yolov8n_pure_fixed.py")
    print("  2. 检查 Instances 是否在 100-300 之间")
    print("  3. 如果仍然很低，可能是数据集问题")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

"""
完整诊断和修复脚本
检查所有可能导致 Instances 低的问题
"""
import hashlib
from pathlib import Path
import shutil

WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def compute_file_hash(file_path):
    """计算文件的MD5哈希"""
    with open(file_path, 'rb') as f:
        return hashlib.md5(f.read()).hexdigest()

def check_file_versions():
    """检查关键文件是否为官方版本"""
    print("=" * 80)
    print("🔍 步骤1: 检查文件版本")
    print("=" * 80)
    
    files_to_check = [
        "ultralytics/utils/loss.py",
        "ultralytics/utils/tal.py",
    ]
    
    all_official = True
    
    for file_rel in files_to_check:
        current_file = WORK_DIR / file_rel
        official_file = OFFICIAL_DIR / file_rel
        
        if not official_file.exists():
            print(f"⚠️  官方文件不存在: {official_file}")
            continue
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {file_rel} - 官方版本")
        else:
            print(f"❌ {file_rel} - 已被修改（需要替换）")
            all_official = False
    
    return all_official

def check_tal_modifications():
    """检查 tal.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤2: 检查 tal.py 中的修改")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查是否有 gt_(-32.0) 这样的过度放宽
    if "gt_(-32" in content or "gt_(-16" in content:
        issues.append("发现 gt_() 被修改为负数（过度放宽正样本选择）")
    
    # 检查 select_candidates_in_gts 函数
    if "def select_candidates_in_gts" in content:
        # 提取这个函数
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 检查接下来的10行
                func_snippet = '\n'.join(lines[i:min(i+15, len(lines))])
                print("\nselect_candidates_in_gts 函数片段:")
                print("-" * 40)
                print(func_snippet[:500])
                print("-" * 40)
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ tal.py 没有发现明显的修改")
        return True

def check_loss_modifications():
    """检查 loss.py 中的关键修改"""
    print("\n" + "=" * 80)
    print("🔍 步骤3: 检查 loss.py 中的修改")
    print("=" * 80)
    
    loss_file = WORK_DIR / "ultralytics/utils/loss.py"
    
    with open(loss_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    issues = []
    
    # 检查 TaskAlignedAssigner 的参数
    if "TaskAlignedAssigner" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "self.assigner = TaskAlignedAssigner" in line:
                print("\nTaskAlignedAssigner 初始化:")
                print("-" * 40)
                print(line)
                print("-" * 40)
                
                # 检查参数
                if "topk=100" in line or "alpha=0.1" in line or "beta=2.0" in line:
                    issues.append("TaskAlignedAssigner 参数被修改（可能导致正负样本分配异常）")
                break
    
    if issues:
        print("❌ 发现以下问题:")
        for issue in issues:
            print(f"   - {issue}")
        return False
    else:
        print("✅ loss.py 没有发现明显的修改")
        return True

def replace_with_official():
    """强制替换为官方版本"""
    print("\n" + "=" * 80)
    print("🔧 步骤4: 强制替换为官方版本")
    print("=" * 80)
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.modified_backup"
        
        # 备份修改过的版本
        shutil.copy2(dst, backup)
        print(f"📦 备份: {filename} -> {filename}.modified_backup")
        
        # 替换为官方版本
        shutil.copy2(src, dst)
        print(f"✅ 替换: {filename}")
    
    # 验证
    print("\n验证替换结果:")
    for filename in files:
        current_file = WORK_DIR / "ultralytics" / "utils" / filename
        official_file = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        
        current_hash = compute_file_hash(current_file)
        official_hash = compute_file_hash(official_file)
        
        if current_hash == official_hash:
            print(f"✅ {filename} - 已成功替换为官方版本")
        else:
            print(f"❌ {filename} - 替换失败！")

def fix_tasks_py():
    """修复 tasks.py"""
    print("\n" + "=" * 80)
    print("🔧 步骤5: 修复 tasks.py")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    modified = False
    
    # 1. 移除 detect_only=True
    if "detect_only=True" in content:
        content = content.replace("v8DetectionLoss(self, detect_only=True)", "v8DetectionLoss(self)")
        print("✅ 移除 detect_only=True 参数")
        modified = True
    
    # 2. 确保有双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        print("⚠️  缺少双检测头过滤逻辑，需要添加")
        # 这里不自动添加，因为需要找到正确的位置
    else:
        print("✅ 双检测头过滤逻辑已存在")
    
    if modified:
        # 备份
        backup = tasks_file.parent / "tasks.py.before_complete_fix"
        with open(backup, 'w', encoding='utf-8') as f:
            f.write(content)
        
        # 写入
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        
        print("✅ tasks.py 已修复")

def clean_cache():
    """清理所有缓存"""
    print("\n" + "=" * 80)
    print("🧹 步骤6: 清理缓存文件")
    print("=" * 80)
    
    import glob
    
    cache_patterns = [
        "/root/autodl-tmp/calibration_dataset/train/labels.cache",
        "/root/autodl-tmp/calibration_dataset/valid/labels.cache",
        "/root/autodl-tmp/ultralytics-main/datasets/*.cache",
    ]
    
    for pattern in cache_patterns:
        if '*' in pattern:
            for cache_file in glob.glob(pattern):
                Path(cache_file).unlink(missing_ok=True)
                print(f"✅ 删除: {cache_file}")
        else:
            cache_file = Path(pattern)
            cache_file.unlink(missing_ok=True)
            if not cache_file.exists():
                print(f"✅ 删除: {pattern}")

def verify_official_tal():
    """验证官方 tal.py 的关键函数"""
    print("\n" + "=" * 80)
    print("🔍 步骤7: 验证官方 tal.py 的关键逻辑")
    print("=" * 80)
    
    tal_file = WORK_DIR / "ultralytics/utils/tal.py"
    
    with open(tal_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 检查 select_candidates_in_gts 的正确实现
    print("\n查找 select_candidates_in_gts 函数...")
    
    if "def select_candidates_in_gts" in content:
        lines = content.split('\n')
        for i, line in enumerate(lines):
            if "def select_candidates_in_gts" in line:
                # 显示函数实现
                func_lines = []
                indent_level = len(line) - len(line.lstrip())
                
                for j in range(i, min(i+20, len(lines))):
                    current_line = lines[j]
                    if j > i and current_line.strip() and not current_line.startswith(' ' * (indent_level + 1)) and current_line[0] != ' ':
                        break
                    func_lines.append(f"{j+1:4d}: {current_line}")
                
                print("\n" + "\n".join(func_lines))
                
                # 检查关键行
                func_text = '\n'.join([lines[k] for k in range(i, min(i+20, len(lines)))])
                
                if ".gt_(0.01)" in func_text or ".gt_(1e-9)" in func_text:
                    print("\n✅ 使用官方的正样本选择逻辑（gt_(0.01) 或 gt_(1e-9)）")
                    return True
                elif "gt_(-32" in func_text or "gt_(-16" in func_text:
                    print("\n❌ 仍在使用修改过的逻辑（负数阈值）")
                    return False
                else:
                    print("\n⚠️  无法确定正样本选择逻辑")
                    return None
    
    return None

def main():
    print("=" * 80)
    print("🚀 完整诊断和修复")
    print("=" * 80)
    print("\n问题症状: Instances 很低（1-6），应该在 100-300")
    print("原因分析: loss.py 或 tal.py 可能仍然被修改过")
    print("\n" + "=" * 80)
    
    # 执行诊断
    is_official = check_file_versions()
    tal_ok = check_tal_modifications()
    loss_ok = check_loss_modifications()
    
    # 如果不是官方版本，强制替换
    if not is_official or not tal_ok or not loss_ok:
        print("\n" + "=" * 80)
        print("⚠️  检测到文件被修改，将强制替换为官方版本")
        print("=" * 80)
        
        input("\n按 Enter 继续替换，或 Ctrl+C 取消...")
        
        replace_with_official()
        fix_tasks_py()
        clean_cache()
        
        # 再次验证
        print("\n" + "=" * 80)
        print("📋 替换后验证")
        print("=" * 80)
        
        verify_official_tal()
        check_file_versions()
    else:
        print("\n" + "=" * 80)
        print("✅ 所有文件都是官方版本")
        print("=" * 80)
        
        # 但仍然清理缓存
        clean_cache()
    
    print("\n" + "=" * 80)
    print("✅ 诊断和修复完成！")
    print("=" * 80)
    print("\n下一步:")
    print("  1. 重新运行训练: python train_yolov8n_pure_fixed.py")
    print("  2. 检查 Instances 是否在 100-300 之间")
    print("  3. 如果仍然很低，可能是数据集问题")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

