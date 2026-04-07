"""
完整检查 safe.yaml 的所有字段，找出可能包含 Windows 路径的地方
"""
import yaml
from pathlib import Path

def check_yaml_completely():
    print("="*80)
    print("🔍 完整检查 safe.yaml")
    print("="*80)
    
    yaml_path = 'datasets/safe.yaml'
    
    print(f"\n【步骤1】读取 {yaml_path}")
    
    # 先读取原始文本
    with open(yaml_path, 'r', encoding='utf-8') as f:
        raw_content = f.read()
    
    print("\n原始文件内容:")
    print("-" * 80)
    print(raw_content)
    print("-" * 80)
    
    # 检查是否包含 Windows 路径特征
    print("\n【步骤2】检查 Windows 路径特征")
    
    has_backslash = '\\' in raw_content
    has_colon_drive = any(f'{letter}:' in raw_content for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    has_windows_separator = '\\\\' in raw_content or '\\ ' in raw_content
    
    print(f"  包含反斜杠 (\\): {'是 ❌' if has_backslash else '否 ✓'}")
    print(f"  包含盘符 (C:, D:, ...): {'是 ❌' if has_colon_drive else '否 ✓'}")
    print(f"  包含 Windows 分隔符: {'是 ❌' if has_windows_separator else '否 ✓'}")
    
    if has_backslash or has_colon_drive:
        print("\n  ❌ 发现 Windows 路径特征！")
        print("\n  包含问题的行:")
        for i, line in enumerate(raw_content.split('\n'), 1):
            if '\\' in line or any(f'{letter}:' in line for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
                print(f"    第{i}行: {line}")
    else:
        print("\n  ✓ 未发现 Windows 路径特征")
    
    # 解析 YAML
    print("\n【步骤3】解析 YAML 结构")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"\n  所有字段:")
    for key, value in data.items():
        print(f"    {key}: {value}")
        
        # 检查每个字段的值
        if isinstance(value, str):
            if '\\' in value or (len(value) > 1 and value[1] == ':'):
                print(f"      ❌ 包含 Windows 路径！")
    
    # 特别检查可能的问题字段
    print("\n【步骤4】检查常见问题字段")
    problem_fields = ['path', 'download', 'yaml_file']
    
    for field in problem_fields:
        if field in data:
            print(f"  {field}: {data[field]}")
            if '\\' in str(data[field]):
                print(f"    ❌ 包含反斜杠！")
        else:
            print(f"  {field}: (未定义)")
    
    print("\n" + "="*80)
    print("📊 检查结果")
    print("="*80)
    
    if has_backslash or has_colon_drive:
        print("❌ safe.yaml 仍包含 Windows 路径，需要手动修复！")
        print("\n修复方法：")
        print("  1. 使用 vim/nano 打开文件")
        print("  2. 找到包含反斜杠或 C: 的行")
        print("  3. 删除或修改为 Linux 格式路径")
    else:
        print("✓ safe.yaml 路径格式正确")
        print("\n问题可能在其他地方，建议：")
        print("  1. 删除可能的缓存：rm -rf datasets/*.cache")
        print("  2. 检查是否有其他 YAML 配置文件")
        print("  3. 直接跳过诊断，开始训练：python train_fixed.py")
    
    print("="*80)

if __name__ == '__main__':
    try:
        check_yaml_completely()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()


完整检查 safe.yaml 的所有字段，找出可能包含 Windows 路径的地方
"""
import yaml
from pathlib import Path

def check_yaml_completely():
    print("="*80)
    print("🔍 完整检查 safe.yaml")
    print("="*80)
    
    yaml_path = 'datasets/safe.yaml'
    
    print(f"\n【步骤1】读取 {yaml_path}")
    
    # 先读取原始文本
    with open(yaml_path, 'r', encoding='utf-8') as f:
        raw_content = f.read()
    
    print("\n原始文件内容:")
    print("-" * 80)
    print(raw_content)
    print("-" * 80)
    
    # 检查是否包含 Windows 路径特征
    print("\n【步骤2】检查 Windows 路径特征")
    
    has_backslash = '\\' in raw_content
    has_colon_drive = any(f'{letter}:' in raw_content for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    has_windows_separator = '\\\\' in raw_content or '\\ ' in raw_content
    
    print(f"  包含反斜杠 (\\): {'是 ❌' if has_backslash else '否 ✓'}")
    print(f"  包含盘符 (C:, D:, ...): {'是 ❌' if has_colon_drive else '否 ✓'}")
    print(f"  包含 Windows 分隔符: {'是 ❌' if has_windows_separator else '否 ✓'}")
    
    if has_backslash or has_colon_drive:
        print("\n  ❌ 发现 Windows 路径特征！")
        print("\n  包含问题的行:")
        for i, line in enumerate(raw_content.split('\n'), 1):
            if '\\' in line or any(f'{letter}:' in line for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'):
                print(f"    第{i}行: {line}")
    else:
        print("\n  ✓ 未发现 Windows 路径特征")
    
    # 解析 YAML
    print("\n【步骤3】解析 YAML 结构")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"\n  所有字段:")
    for key, value in data.items():
        print(f"    {key}: {value}")
        
        # 检查每个字段的值
        if isinstance(value, str):
            if '\\' in value or (len(value) > 1 and value[1] == ':'):
                print(f"      ❌ 包含 Windows 路径！")
    
    # 特别检查可能的问题字段
    print("\n【步骤4】检查常见问题字段")
    problem_fields = ['path', 'download', 'yaml_file']
    
    for field in problem_fields:
        if field in data:
            print(f"  {field}: {data[field]}")
            if '\\' in str(data[field]):
                print(f"    ❌ 包含反斜杠！")
        else:
            print(f"  {field}: (未定义)")
    
    print("\n" + "="*80)
    print("📊 检查结果")
    print("="*80)
    
    if has_backslash or has_colon_drive:
        print("❌ safe.yaml 仍包含 Windows 路径，需要手动修复！")
        print("\n修复方法：")
        print("  1. 使用 vim/nano 打开文件")
        print("  2. 找到包含反斜杠或 C: 的行")
        print("  3. 删除或修改为 Linux 格式路径")
    else:
        print("✓ safe.yaml 路径格式正确")
        print("\n问题可能在其他地方，建议：")
        print("  1. 删除可能的缓存：rm -rf datasets/*.cache")
        print("  2. 检查是否有其他 YAML 配置文件")
        print("  3. 直接跳过诊断，开始训练：python train_fixed.py")
    
    print("="*80)

if __name__ == '__main__':
    try:
        check_yaml_completely()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()

