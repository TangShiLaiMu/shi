"""
检查 train_json.txt 等文件中是否包含 Windows 路径
"""
from pathlib import Path

def check_image_lists():
    print("="*80)
    print("🔍 检查图像列表文件中的路径格式")
    print("="*80)
    
    files_to_check = [
        'datasets/train_json.txt',
        'datasets/val_json.txt',
        'datasets/test_json.txt'
    ]
    
    for file_path in files_to_check:
        print(f"\n【检查】{file_path}")
        
        if not Path(file_path).exists():
            print(f"  ⚠️  文件不存在")
            continue
        
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        print(f"  总行数: {len(lines)}")
        
        # 检查前5行
        print(f"  前5行路径:")
        windows_paths = 0
        linux_paths = 0
        
        for i, line in enumerate(lines[:5]):
            path = line.strip()
            print(f"    {i+1}: {path[:80]}...")
            
            # 检查是否是 Windows 路径
            if '\\' in path or (len(path) > 1 and path[1] == ':'):
                windows_paths += 1
                print(f"       ❌ 包含 Windows 路径格式！")
            elif path.startswith('/root/') or path.startswith('autodl-tmp/'):
                linux_paths += 1
                print(f"       ✓ Linux 路径格式")
            else:
                print(f"       ⚠️  路径格式未知")
        
        # 统计整个文件
        print(f"\n  统计整个文件:")
        total_windows = sum(1 for line in lines if '\\' in line or (len(line.strip()) > 1 and line.strip()[1] == ':'))
        total_linux = sum(1 for line in lines if line.strip().startswith('/'))
        
        print(f"    Windows 路径: {total_windows} 条")
        print(f"    Linux 路径: {total_linux} 条")
        print(f"    其他格式: {len(lines) - total_windows - total_linux} 条")
        
        if total_windows > 0:
            print(f"\n  ❌ 发现 {total_windows} 条 Windows 路径，需要修复！")
        else:
            print(f"\n  ✓ 所有路径格式正确")
    
    print("\n" + "="*80)
    print("💡 修复建议：")
    print("="*80)
    print("如果发现 Windows 路径，使用以下命令修复：")
    print("")
    print("cd /root/autodl-tmp/ultralytics-main/datasets")
    print("")
    print("# 方案1：如果路径是 'autodl-tmp/...'，添加 /root/ 前缀")
    print("sed -i 's|^autodl-tmp/|/root/autodl-tmp/|' train_json.txt")
    print("sed -i 's|^autodl-tmp/|/root/autodl-tmp/|' val_json.txt")
    print("sed -i 's|^autodl-tmp/|/root/autodl-tmp/|' test_json.txt")
    print("")
    print("# 方案2：如果路径包含 C:\\ 或其他 Windows 格式，需要完全重新生成")
    print("# （请提供一个样例路径，我会生成修复命令）")
    print("="*80)

if __name__ == '__main__':
    try:
        check_image_lists()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()

