"""
修复远程服务器上的 safe.yaml，将 Windows 路径改为相对路径
"""
import yaml
from pathlib import Path

def fix_safe_yaml():
    yaml_path = Path('datasets/safe.yaml')
    
    print("="*80)
    print("🔧 修复 safe.yaml 路径配置")
    print("="*80)
    
    # 读取当前配置
    print(f"\n【步骤1】读取 {yaml_path}")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    # 显示当前的 train/val/test 路径
    print("\n当前路径配置:")
    for line in lines:
        if line.strip().startswith(('train:', 'val:', 'test:')):
            print(f"  {line.rstrip()}")
    
    # 修复路径
    print("\n【步骤2】修复路径（改为相对路径）")
    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('train:'):
            new_lines.append('train: train_json.txt\n')
            print("  ✓ train: train_json.txt")
        elif stripped.startswith('val:'):
            new_lines.append('val: val_json.txt\n')
            print("  ✓ val: val_json.txt")
        elif stripped.startswith('test:'):
            new_lines.append('test: test_json.txt\n')
            print("  ✓ test: test_json.txt")
        else:
            new_lines.append(line)
    
    # 写回文件
    print("\n【步骤3】保存修复后的配置")
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.writelines(new_lines)
    
    print(f"  ✓ 已保存到 {yaml_path}")
    
    # 验证
    print("\n【步骤4】验证修复结果")
    with open(yaml_path, 'r', encoding='utf-8') as f:
        data = yaml.safe_load(f)
    
    print(f"  train: {data['train']}")
    print(f"  val: {data['val']}")
    print(f"  test: {data['test']}")
    print(f"  nc: {data['nc']}")
    
    # 检查是否包含 Windows 路径
    has_windows_path = False
    for key in ['train', 'val', 'test']:
        if '\\' in str(data[key]) or ':' in str(data[key]):
            print(f"  ❌ 警告：{key} 仍包含绝对路径！")
            has_windows_path = True
    
    if not has_windows_path:
        print("\n✅ 修复成功！所有路径已改为相对路径。")
    else:
        print("\n⚠️  部分路径未修复，请手动检查。")
    
    print("="*80)

if __name__ == '__main__':
    try:
        fix_safe_yaml()
    except Exception as e:
        print(f"\n❌ 修复失败：{e}")
        import traceback
        traceback.print_exc()

