#!/usr/bin/env python3
"""
详细对比YOLOv8-main（纯净v8.0.29）和修改后的ultralytics-main
重点关注损失函数、检测头、TAL相关的差异
"""

import difflib
from pathlib import Path
import re

def highlight_critical_changes(diff_lines):
    """高亮显示关键修改"""
    critical_keywords = [
        r'topk\s*=',
        r'alpha\s*=', 
        r'beta\s*=',
        r'gt_\(',
        r'FTInfer',
        r'双检测头',
        r'激进',
        r'修复',
        r'len\(preds\)\s*==\s*6',
    ]
    
    critical_lines = []
    for i, line in enumerate(diff_lines):
        for keyword in critical_keywords:
            if re.search(keyword, line):
                critical_lines.append((i, line, keyword))
                break
    
    return critical_lines

def compare_files(pure_file, modified_file, file_desc):
    """对比两个文件并高亮关键差异"""
    print("\n" + "=" * 80)
    print(f"📄 对比: {file_desc}")
    print("=" * 80)
    
    if not pure_file.exists():
        print(f"⚠️  纯净版文件不存在: {pure_file}")
        return
    
    if not modified_file.exists():
        print(f"⚠️  修改版文件不存在: {modified_file}")
        return
    
    # 读取文件
    with open(pure_file, 'r', encoding='utf-8', errors='ignore') as f:
        pure_lines = f.readlines()
    
    with open(modified_file, 'r', encoding='utf-8', errors='ignore') as f:
        modified_lines = f.readlines()
    
    # 生成diff
    diff = difflib.unified_diff(
        pure_lines,
        modified_lines,
        fromfile=f'纯净版/{pure_file.name}',
        tofile=f'修改版/{modified_file.name}',
        lineterm=''
    )
    
    diff_lines = list(diff)
    
    if not diff_lines:
        print(f"✅ 文件完全一致")
        return
    
    # 统计差异
    added = len([l for l in diff_lines if l.startswith('+')])
    removed = len([l for l in diff_lines if l.startswith('-')])
    
    print(f"\n📊 差异统计:")
    print(f"  总差异行数: {len(diff_lines)}")
    print(f"  新增: {added} 行")
    print(f"  删除: {removed} 行")
    
    # 查找关键修改
    critical = highlight_critical_changes(diff_lines)
    
    if critical:
        print(f"\n🔥 发现 {len(critical)} 处关键修改:")
        for idx, (line_num, line, keyword) in enumerate(critical[:10], 1):
            print(f"\n  [{idx}] 匹配关键词: {keyword}")
            # 显示上下文
            start = max(0, line_num - 2)
            end = min(len(diff_lines), line_num + 3)
            for i in range(start, end):
                marker = ">>>" if i == line_num else "   "
                print(f"    {marker} {diff_lines[i][:120]}")
        
        if len(critical) > 10:
            print(f"\n  ... 还有 {len(critical) - 10} 处关键修改")
    
    # 显示前50行完整diff（用于参考）
    print(f"\n📝 前50行完整diff:")
    for line in diff_lines[:50]:
        # 颜色标记（在终端中）
        if line.startswith('+++') or line.startswith('---'):
            print(f"\033[1;36m{line}\033[0m")  # 青色
        elif line.startswith('+'):
            print(f"\033[0;32m{line}\033[0m")  # 绿色
        elif line.startswith('-'):
            print(f"\033[0;31m{line}\033[0m")  # 红色
        elif line.startswith('@@'):
            print(f"\033[1;33m{line}\033[0m")  # 黄色
        else:
            print(line)
    
    if len(diff_lines) > 50:
        print(f"\n... 还有 {len(diff_lines) - 50} 行差异（已省略）")

def extract_key_values(file_path, patterns):
    """从文件中提取关键参数值"""
    if not file_path.exists():
        return {}
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    results = {}
    for name, pattern in patterns.items():
        matches = re.findall(pattern, content)
        if matches:
            results[name] = matches
    
    return results

print("=" * 80)
print("🔍 损失函数和检测头详细对比分析")
print("=" * 80)

# 路径配置
pure_base = Path('YOLOv8-main')
modified_base = Path('.')

# 关键文件对比
comparisons = [
    ('ultralytics/utils/loss.py', '损失函数 (v8DetectionLoss)'),
    ('ultralytics/utils/tal.py', '任务对齐分配器 (TaskAlignedAssigner)'),
    ('ultralytics/nn/modules/head.py', '检测头 (Detect)'),
]

for rel_path, desc in comparisons:
    pure_file = pure_base / rel_path
    modified_file = modified_base / rel_path
    compare_files(pure_file, modified_file, desc)

# 特殊分析：提取关键参数
print("\n" + "=" * 80)
print("🔍 关键参数提取对比")
print("=" * 80)

# TAL参数
tal_patterns = {
    'topk初始化': r'self\.topk\s*=\s*(\d+)',
    'alpha初始化': r'self\.alpha\s*=\s*([\d.]+)',
    'beta初始化': r'self\.beta\s*=\s*([\d.]+)',
    'gt_调用': r'\.gt_?\(([^)]+)\)',
}

print("\n📊 TaskAlignedAssigner参数对比:")
pure_tal = pure_base / 'ultralytics/utils/tal.py'
modified_tal = modified_base / 'ultralytics/utils/tal.py'

pure_params = extract_key_values(pure_tal, tal_patterns)
modified_params = extract_key_values(modified_tal, tal_patterns)

for key in tal_patterns.keys():
    pure_val = pure_params.get(key, ['未找到'])
    modified_val = modified_params.get(key, ['未找到'])
    
    status = "✅" if pure_val == modified_val else "⚠️ "
    print(f"\n  {status} {key}:")
    print(f"    纯净版: {pure_val}")
    print(f"    修改版: {modified_val}")

# Loss参数
loss_patterns = {
    'TaskAlignedAssigner调用': r'TaskAlignedAssigner\(([^)]+)\)',
    'topk传参': r'topk\s*=\s*(\d+)',
    'alpha传参': r'alpha\s*=\s*([\d.]+)',
    'beta传参': r'beta\s*=\s*([\d.]+)',
}

print("\n📊 v8DetectionLoss中的Assigner参数:")
pure_loss = pure_base / 'ultralytics/utils/loss.py'
modified_loss = modified_base / 'ultralytics/utils/loss.py'

pure_loss_params = extract_key_values(pure_loss, loss_patterns)
modified_loss_params = extract_key_values(modified_loss, loss_patterns)

for key in loss_patterns.keys():
    pure_val = pure_loss_params.get(key, ['未找到'])
    modified_val = modified_loss_params.get(key, ['未找到'])
    
    status = "✅" if pure_val == modified_val else "⚠️ "
    print(f"\n  {status} {key}:")
    print(f"    纯净版: {pure_val[:3] if len(pure_val) > 3 else pure_val}")
    print(f"    修改版: {modified_val[:3] if len(modified_val) > 3 else modified_val}")

# 总结
print("\n" + "=" * 80)
print("📋 问题总结")
print("=" * 80)

print("\n根据对比结果，主要问题可能包括:")
print("  1. ⚠️  TaskAlignedAssigner参数被修改（topk, alpha, beta）")
print("  2. ⚠️  select_candidates_in_gts中的gt_()被修改（激进扩大正样本区域）")
print("  3. ⚠️  v8DetectionLoss中添加了双检测头处理（可能有bug）")
print("  4. ⚠️  可能有其他边界条件处理不当")

print("\n建议修复策略:")
print("  方案A: 替换整个ultralytics/utils/目录为纯净版")
print("         python restore_official_utils_complete.py")
print("  方案B: 手动回滚上述关键修改")
print("  方案C: 直接使用YOLOv8-main训练")
print("         cd YOLOv8-main && python train_full.py")

print("\n" + "=" * 80)


"""
详细对比YOLOv8-main（纯净v8.0.29）和修改后的ultralytics-main
重点关注损失函数、检测头、TAL相关的差异
"""

import difflib
from pathlib import Path
import re

def highlight_critical_changes(diff_lines):
    """高亮显示关键修改"""
    critical_keywords = [
        r'topk\s*=',
        r'alpha\s*=', 
        r'beta\s*=',
        r'gt_\(',
        r'FTInfer',
        r'双检测头',
        r'激进',
        r'修复',
        r'len\(preds\)\s*==\s*6',
    ]
    
    critical_lines = []
    for i, line in enumerate(diff_lines):
        for keyword in critical_keywords:
            if re.search(keyword, line):
                critical_lines.append((i, line, keyword))
                break
    
    return critical_lines

def compare_files(pure_file, modified_file, file_desc):
    """对比两个文件并高亮关键差异"""
    print("\n" + "=" * 80)
    print(f"📄 对比: {file_desc}")
    print("=" * 80)
    
    if not pure_file.exists():
        print(f"⚠️  纯净版文件不存在: {pure_file}")
        return
    
    if not modified_file.exists():
        print(f"⚠️  修改版文件不存在: {modified_file}")
        return
    
    # 读取文件
    with open(pure_file, 'r', encoding='utf-8', errors='ignore') as f:
        pure_lines = f.readlines()
    
    with open(modified_file, 'r', encoding='utf-8', errors='ignore') as f:
        modified_lines = f.readlines()
    
    # 生成diff
    diff = difflib.unified_diff(
        pure_lines,
        modified_lines,
        fromfile=f'纯净版/{pure_file.name}',
        tofile=f'修改版/{modified_file.name}',
        lineterm=''
    )
    
    diff_lines = list(diff)
    
    if not diff_lines:
        print(f"✅ 文件完全一致")
        return
    
    # 统计差异
    added = len([l for l in diff_lines if l.startswith('+')])
    removed = len([l for l in diff_lines if l.startswith('-')])
    
    print(f"\n📊 差异统计:")
    print(f"  总差异行数: {len(diff_lines)}")
    print(f"  新增: {added} 行")
    print(f"  删除: {removed} 行")
    
    # 查找关键修改
    critical = highlight_critical_changes(diff_lines)
    
    if critical:
        print(f"\n🔥 发现 {len(critical)} 处关键修改:")
        for idx, (line_num, line, keyword) in enumerate(critical[:10], 1):
            print(f"\n  [{idx}] 匹配关键词: {keyword}")
            # 显示上下文
            start = max(0, line_num - 2)
            end = min(len(diff_lines), line_num + 3)
            for i in range(start, end):
                marker = ">>>" if i == line_num else "   "
                print(f"    {marker} {diff_lines[i][:120]}")
        
        if len(critical) > 10:
            print(f"\n  ... 还有 {len(critical) - 10} 处关键修改")
    
    # 显示前50行完整diff（用于参考）
    print(f"\n📝 前50行完整diff:")
    for line in diff_lines[:50]:
        # 颜色标记（在终端中）
        if line.startswith('+++') or line.startswith('---'):
            print(f"\033[1;36m{line}\033[0m")  # 青色
        elif line.startswith('+'):
            print(f"\033[0;32m{line}\033[0m")  # 绿色
        elif line.startswith('-'):
            print(f"\033[0;31m{line}\033[0m")  # 红色
        elif line.startswith('@@'):
            print(f"\033[1;33m{line}\033[0m")  # 黄色
        else:
            print(line)
    
    if len(diff_lines) > 50:
        print(f"\n... 还有 {len(diff_lines) - 50} 行差异（已省略）")

def extract_key_values(file_path, patterns):
    """从文件中提取关键参数值"""
    if not file_path.exists():
        return {}
    
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
    
    results = {}
    for name, pattern in patterns.items():
        matches = re.findall(pattern, content)
        if matches:
            results[name] = matches
    
    return results

print("=" * 80)
print("🔍 损失函数和检测头详细对比分析")
print("=" * 80)

# 路径配置
pure_base = Path('YOLOv8-main')
modified_base = Path('.')

# 关键文件对比
comparisons = [
    ('ultralytics/utils/loss.py', '损失函数 (v8DetectionLoss)'),
    ('ultralytics/utils/tal.py', '任务对齐分配器 (TaskAlignedAssigner)'),
    ('ultralytics/nn/modules/head.py', '检测头 (Detect)'),
]

for rel_path, desc in comparisons:
    pure_file = pure_base / rel_path
    modified_file = modified_base / rel_path
    compare_files(pure_file, modified_file, desc)

# 特殊分析：提取关键参数
print("\n" + "=" * 80)
print("🔍 关键参数提取对比")
print("=" * 80)

# TAL参数
tal_patterns = {
    'topk初始化': r'self\.topk\s*=\s*(\d+)',
    'alpha初始化': r'self\.alpha\s*=\s*([\d.]+)',
    'beta初始化': r'self\.beta\s*=\s*([\d.]+)',
    'gt_调用': r'\.gt_?\(([^)]+)\)',
}

print("\n📊 TaskAlignedAssigner参数对比:")
pure_tal = pure_base / 'ultralytics/utils/tal.py'
modified_tal = modified_base / 'ultralytics/utils/tal.py'

pure_params = extract_key_values(pure_tal, tal_patterns)
modified_params = extract_key_values(modified_tal, tal_patterns)

for key in tal_patterns.keys():
    pure_val = pure_params.get(key, ['未找到'])
    modified_val = modified_params.get(key, ['未找到'])
    
    status = "✅" if pure_val == modified_val else "⚠️ "
    print(f"\n  {status} {key}:")
    print(f"    纯净版: {pure_val}")
    print(f"    修改版: {modified_val}")

# Loss参数
loss_patterns = {
    'TaskAlignedAssigner调用': r'TaskAlignedAssigner\(([^)]+)\)',
    'topk传参': r'topk\s*=\s*(\d+)',
    'alpha传参': r'alpha\s*=\s*([\d.]+)',
    'beta传参': r'beta\s*=\s*([\d.]+)',
}

print("\n📊 v8DetectionLoss中的Assigner参数:")
pure_loss = pure_base / 'ultralytics/utils/loss.py'
modified_loss = modified_base / 'ultralytics/utils/loss.py'

pure_loss_params = extract_key_values(pure_loss, loss_patterns)
modified_loss_params = extract_key_values(modified_loss, loss_patterns)

for key in loss_patterns.keys():
    pure_val = pure_loss_params.get(key, ['未找到'])
    modified_val = modified_loss_params.get(key, ['未找到'])
    
    status = "✅" if pure_val == modified_val else "⚠️ "
    print(f"\n  {status} {key}:")
    print(f"    纯净版: {pure_val[:3] if len(pure_val) > 3 else pure_val}")
    print(f"    修改版: {modified_val[:3] if len(modified_val) > 3 else modified_val}")

# 总结
print("\n" + "=" * 80)
print("📋 问题总结")
print("=" * 80)

print("\n根据对比结果，主要问题可能包括:")
print("  1. ⚠️  TaskAlignedAssigner参数被修改（topk, alpha, beta）")
print("  2. ⚠️  select_candidates_in_gts中的gt_()被修改（激进扩大正样本区域）")
print("  3. ⚠️  v8DetectionLoss中添加了双检测头处理（可能有bug）")
print("  4. ⚠️  可能有其他边界条件处理不当")

print("\n建议修复策略:")
print("  方案A: 替换整个ultralytics/utils/目录为纯净版")
print("         python restore_official_utils_complete.py")
print("  方案B: 手动回滚上述关键修改")
print("  方案C: 直接使用YOLOv8-main训练")
print("         cd YOLOv8-main && python train_full.py")

print("\n" + "=" * 80)

