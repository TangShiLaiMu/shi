#!/usr/bin/env python3
"""
检查本地labels目录中是否有.ft文件
"""

from pathlib import Path

print("=" * 80)
print("🔍 检查.ft文件")
print("=" * 80)

# 检查两个labels目录
dirs_to_check = [
    Path(r'F:\PPE1\calibration_dataset\train\labels'),
    Path(r'F:\PPE1\train\labels'),
]

for dir_path in dirs_to_check:
    print(f"\n【{dir_path}】")
    
    if not dir_path.exists():
        print(f"  ❌ 目录不存在")
        continue
    
    txt_files = list(dir_path.glob('*.txt'))
    ft_files = list(dir_path.glob('*.ft'))
    
    print(f"  .txt文件: {len(txt_files)}个")
    print(f"  .ft文件:  {len(ft_files)}个")
    
    if ft_files:
        # 检查第一个.ft文件的内容
        first_ft = ft_files[0]
        with open(first_ft, 'r') as f:
            first_line = f.readline().strip()
        
        parts = first_line.split()
        print(f"\n  第一个.ft文件: {first_ft.name}")
        print(f"    第一行: {first_line[:100]}...")
        print(f"    类别ID: {parts[0]}")
        print(f"    傅里叶系数维度: {len(parts)-1}维")
        
        # 检查是否所有.txt都有对应的.ft
        txt_stems = {f.stem for f in txt_files}
        ft_stems = {f.stem for f in ft_files}
        
        missing_ft = txt_stems - ft_stems
        if missing_ft:
            print(f"\n  ⚠️  {len(missing_ft)}个.txt文件缺少对应的.ft")
            print(f"    前10个缺失: {list(missing_ft)[:10]}")
        else:
            print(f"\n  ✅ 所有.txt文件都有对应的.ft")
    else:
        print(f"\n  ❌ 没有.ft文件！")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)

print("""
如果某个目录没有.ft文件：
1. 使用convert_all_splits_labelme.py重新转换
2. 确保参数terms=4（生成18维Fourier系数）

如果已有.ft文件：
1. 确认.ft文件的Fourier系数维度是18维（2 + 4×4）
2. 将有.ft文件的labels目录上传到远程服务器
3. 确保远程服务器的safe.yaml配置了ft_coef: 4
""")

print("=" * 80)


"""
检查本地labels目录中是否有.ft文件
"""

from pathlib import Path

print("=" * 80)
print("🔍 检查.ft文件")
print("=" * 80)

# 检查两个labels目录
dirs_to_check = [
    Path(r'F:\PPE1\calibration_dataset\train\labels'),
    Path(r'F:\PPE1\train\labels'),
]

for dir_path in dirs_to_check:
    print(f"\n【{dir_path}】")
    
    if not dir_path.exists():
        print(f"  ❌ 目录不存在")
        continue
    
    txt_files = list(dir_path.glob('*.txt'))
    ft_files = list(dir_path.glob('*.ft'))
    
    print(f"  .txt文件: {len(txt_files)}个")
    print(f"  .ft文件:  {len(ft_files)}个")
    
    if ft_files:
        # 检查第一个.ft文件的内容
        first_ft = ft_files[0]
        with open(first_ft, 'r') as f:
            first_line = f.readline().strip()
        
        parts = first_line.split()
        print(f"\n  第一个.ft文件: {first_ft.name}")
        print(f"    第一行: {first_line[:100]}...")
        print(f"    类别ID: {parts[0]}")
        print(f"    傅里叶系数维度: {len(parts)-1}维")
        
        # 检查是否所有.txt都有对应的.ft
        txt_stems = {f.stem for f in txt_files}
        ft_stems = {f.stem for f in ft_files}
        
        missing_ft = txt_stems - ft_stems
        if missing_ft:
            print(f"\n  ⚠️  {len(missing_ft)}个.txt文件缺少对应的.ft")
            print(f"    前10个缺失: {list(missing_ft)[:10]}")
        else:
            print(f"\n  ✅ 所有.txt文件都有对应的.ft")
    else:
        print(f"\n  ❌ 没有.ft文件！")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)

print("""
如果某个目录没有.ft文件：
1. 使用convert_all_splits_labelme.py重新转换
2. 确保参数terms=4（生成18维Fourier系数）

如果已有.ft文件：
1. 确认.ft文件的Fourier系数维度是18维（2 + 4×4）
2. 将有.ft文件的labels目录上传到远程服务器
3. 确保远程服务器的safe.yaml配置了ft_coef: 4
""")

print("=" * 80)

