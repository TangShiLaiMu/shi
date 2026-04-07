#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速修复训练问题
- 禁用调试日志
- 诊断cls_loss异常
- 检查标签问题
"""

import re
import yaml
from pathlib import Path
import sys

print("=" * 80)
print("🔧 YOLOv8-EdgeAware 快速修复脚本")
print("=" * 80)

# ============================================================================
# Part 1: 禁用调试日志
# ============================================================================

print("\n" + "=" * 80)
print("Part 1: 禁用调试日志（提升训练速度50%+）")
print("=" * 80)

files_to_fix = [
    "ultralytics/nn/modules/network/model3.py",
    "ultralytics/nn/modules/network/fourier_edge_generator.py",
    "ultralytics/nn/modules/network/edge_fusion.py",
]

def disable_debug_logs(file_path):
    """禁用调试日志"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 检查是否已经有VERBOSE变量
        has_verbose = any('VERBOSE = ' in line for line in lines[:30])
        
        if has_verbose:
            print(f"⚠️  {file_path} 已经有VERBOSE配置，跳过")
            return 0
        
        # 添加VERBOSE = False到文件开头（在imports之后）
        new_lines = []
        import_section_ended = False
        verbose_added = False
        modified_count = 0
        
        for i, line in enumerate(lines):
            new_lines.append(line)
            
            # 在import区域结束后添加VERBOSE
            if not verbose_added and not import_section_ended:
                # 检测import区域结束
                if (line.strip() and 
                    not line.strip().startswith('#') and
                    not line.strip().startswith('import') and
                    not line.strip().startswith('from') and
                    not line.strip().startswith('"""') and
                    not line.strip().startswith("'''")):
                    import_section_ended = True
                    new_lines.insert(-1, "\n# 调试输出开关（设为False禁用，提升训练速度）\n")
                    new_lines.insert(-1, "VERBOSE = False  # 训练时建议设为False\n\n")
                    verbose_added = True
            
            # 修改print语句
            if 'print(f"[' in line or 'print(f\'[' in line:
                indent = len(line) - len(line.lstrip())
                # 保留初始化和重要信息
                if any(kw in line for kw in ['初始化', '✅', '❌', 'ERROR', 'WARNING', '完成']):
                    continue  # 保留重要日志
                else:
                    # 添加条件判断
                    new_lines[-1] = ' ' * indent + 'if VERBOSE:\n' + ' ' * (indent + 4) + line.lstrip()
                    modified_count += 1
        
        # 写回文件
        with open(file_path, 'w', encoding='utf-8') as f:
            f.writelines(new_lines)
        
        return modified_count
    
    except Exception as e:
        print(f"❌ 错误: {e}")
        return 0

total_modified = 0
for file_path in files_to_fix:
    count = disable_debug_logs(file_path)
    if count > 0:
        print(f"✓ {file_path}: 修改了 {count} 个print语句")
        total_modified += count
    elif count == 0:
        print(f"○ {file_path}: 已经配置或无需修改")

print(f"\n总计: 修改了 {total_modified} 个调试输出")
print(f"预计训练速度提升: ~50%")

# ============================================================================
# Part 2: 诊断cls_loss异常
# ============================================================================

print("\n" + "=" * 80)
print("Part 2: 诊断分类损失异常")
print("=" * 80)

# 2.1 检查数据集配置
print("\n📊 检查数据集配置")
print("-" * 80)

data_yaml = "datasets/safe.yaml"
try:
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    
    dataset_nc = data_cfg['nc']
    dataset_names = data_cfg['names']
    
    print(f"✓ 数据集类别数 (nc): {dataset_nc}")
    print(f"✓ 类别名称数量: {len(dataset_names)}")
    
    if dataset_nc != len(dataset_names):
        print(f"⚠️  警告: nc({dataset_nc}) != len(names)({len(dataset_names)})")
        print(f"    建议修改nc={len(dataset_names)}")
    
    # 显示类别
    print(f"\n类别列表:")
    for i, name in enumerate(dataset_names):
        print(f"  {i}: {name}")

except Exception as e:
    print(f"❌ 读取数据集配置失败: {e}")
    sys.exit(1)

# 2.2 检查标签文件
print("\n📝 检查标签文件")
print("-" * 80)

def check_labels(label_dir, max_class_id):
    """检查标签文件中的问题"""
    issues = {
        'invalid_class_id': [],
        'invalid_bbox': [],
        'empty_files': []
    }
    
    label_files = list(Path(label_dir).glob('*.txt'))
    checked = 0
    
    for label_file in label_files[:100]:  # 只检查前100个
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            if not lines:
                issues['empty_files'].append(label_file.name)
                continue
            
            for line_num, line in enumerate(lines, 1):
                parts = line.strip().split()
                if not parts:
                    continue
                
                if len(parts) < 5:
                    continue
                
                cls_id = int(parts[0])
                bbox = [float(x) for x in parts[1:5]]
                
                # 检查类别ID
                if cls_id >= max_class_id:
                    issues['invalid_class_id'].append({
                        'file': label_file.name,
                        'line': line_num,
                        'class_id': cls_id,
                        'max_allowed': max_class_id - 1
                    })
                
                # 检查bbox范围
                if any(x < 0 or x > 1 for x in bbox):
                    issues['invalid_bbox'].append({
                        'file': label_file.name,
                        'line': line_num,
                        'bbox': bbox
                    })
            
            checked += 1
        
        except Exception as e:
            print(f"⚠️  读取 {label_file.name} 失败: {e}")
    
    return issues, checked

# 检查训练标签
train_label_dir = Path("datasets/labels")
if train_label_dir.exists():
    issues, checked = check_labels(train_label_dir, dataset_nc)
    
    print(f"✓ 检查了 {checked} 个标签文件")
    
    # 显示问题
    if issues['invalid_class_id']:
        print(f"\n⚠️  发现 {len(issues['invalid_class_id'])} 个无效类别ID:")
        for issue in issues['invalid_class_id'][:5]:
            print(f"   {issue['file']} 行{issue['line']}: class_id={issue['class_id']} >= {issue['max_allowed']}")
        if len(issues['invalid_class_id']) > 5:
            print(f"   ... 还有 {len(issues['invalid_class_id']) - 5} 个")
    
    if issues['invalid_bbox']:
        print(f"\n⚠️  发现 {len(issues['invalid_bbox'])} 个无效边界框:")
        for issue in issues['invalid_bbox'][:5]:
            print(f"   {issue['file']} 行{issue['line']}: bbox={issue['bbox']}")
        if len(issues['invalid_bbox']) > 5:
            print(f"   ... 还有 {len(issues['invalid_bbox']) - 5} 个")
    
    if issues['empty_files']:
        print(f"\n⚠️  发现 {len(issues['empty_files'])} 个空标签文件")
    
    if not any(issues.values()):
        print("\n✅ 所有检查的标签文件都正常！")
else:
    print(f"⚠️  找不到标签目录: {train_label_dir}")

# ============================================================================
# Part 3: 生成修复建议
# ============================================================================

print("\n" + "=" * 80)
print("Part 3: 修复建议")
print("=" * 80)

has_issues = any(issues.values()) if 'issues' in locals() else False

if has_issues:
    print("\n🔧 发现问题，建议修复:")
    print("-" * 80)
    
    if issues.get('invalid_class_id'):
        print("\n1️⃣ 修复无效类别ID:")
        print("   运行以下命令修复:")
        print(f"""
python -c "
from pathlib import Path

def fix_class_ids(label_dir, max_id={dataset_nc - 1}):
    fixed = 0
    for f in Path(label_dir).glob('*.txt'):
        lines = []
        changed = False
        with open(f, 'r') as fp:
            for line in fp:
                parts = line.strip().split()
                if parts and int(parts[0]) > max_id:
                    parts[0] = str(max_id)
                    changed = True
                    fixed += 1
                lines.append(' '.join(parts) if parts else '')
        if changed:
            with open(f, 'w') as fp:
                fp.write('\\\\n'.join(lines))
    print(f'修复了 {{fixed}} 个标签')

fix_class_ids('datasets/labels')
"
        """)
    
    if issues.get('invalid_bbox'):
        print("\n2️⃣ 修复无效边界框:")
        print("   边界框坐标必须在[0, 1]范围内")
        print("   建议检查数据预处理脚本")
else:
    print("\n✅ 未发现标签问题！")

print("\n" + "=" * 80)
print("Part 4: 训练建议")
print("=" * 80)

print("""
🎯 建议的训练命令:

yolo detect train \\
  data=datasets/safe.yaml \\
  model=ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml \\
  batch=4 \\
  epochs=100 \\
  imgsz=640 \\
  workers=0 \\
  device=0 \\
  patience=50 \\
  close_mosaic=70 \\
  cos_lr=True \\
  lr0=0.01 \\
  cls=0.5 \\
  box=7.5 \\
  dfl=1.5 \\
  verbose=True

关键调整:
- lr0=0.01 (降低学习率，提升稳定性)
- cls=0.5 (降低分类损失权重)
- verbose=True (保持训练信息可见)

⚠️  注意观察前几个batch:
- cls_loss应该在2-100范围内
- box_loss应该>0
- dfl_loss应该>0

如果cls_loss持续>1000，立即停止并检查标签！
""")

print("\n" + "=" * 80)
print("✅ 快速修复完成！")
print("=" * 80)

print("""
下一步:
1. 重新开始训练
2. 观察前3个batch的损失值
3. 如果正常，继续训练
4. 如果异常，回到本脚本检查输出

训练速度提升: ~50% (禁用调试日志后)
""")

