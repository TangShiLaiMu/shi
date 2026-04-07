#!/usr/bin/env python3
"""
检查远程服务器上所有可能的labels目录
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查远程服务器labels目录结构")
print("=" * 80)

# 检查所有可能的labels目录
possible_dirs = [
    Path('/root/autodl-tmp/calibration_dataset/train/labels'),
    Path('/root/autodl-tmp/calibration_dataset/train'),
    Path('/root/autodl-tmp/ultralytics-main/datasets/labels'),
    Path('/root/autodl-tmp/train/labels'),
    Path('/root/autodl-tmp/PPE1/train/labels'),
]

print("\n【扫描可能的labels目录】")
for dir_path in possible_dirs:
    if dir_path.exists():
        txt_files = list(dir_path.glob('*.txt'))
        print(f"✅ {dir_path}")
        print(f"   {len(txt_files)} 个.txt文件")
        
        # 快速统计前100个文件的类别
        if txt_files:
            class_count = defaultdict(int)
            for txt_file in txt_files[:100]:
                try:
                    with open(txt_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                cls_id = int(parts[0])
                                class_count[cls_id] += 1
                except:
                    pass
            
            unique_classes = sorted(class_count.keys())
            print(f"   前100个文件包含类别: {unique_classes}")
            print(f"   类别数量: {len(unique_classes)}/8")
    else:
        print(f"❌ {dir_path} (不存在)")

print("\n" + "=" * 80)
print("🔍 检查safe.yaml和safe_vanilla.yaml中的路径")
print("=" * 80)

import yaml

yaml_files = [
    '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
    '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
]

for yaml_file in yaml_files:
    yaml_path = Path(yaml_file)
    if yaml_path.exists():
        print(f"\n【{yaml_path.name}】")
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        print(f"  train: {data.get('train', 'N/A')}")
        print(f"  val: {data.get('val', 'N/A')}")
        print(f"  nc: {data.get('nc', 'N/A')}")
        
        # 检查train路径指向的文件
        train_list = data.get('train', '')
        if train_list and not train_list.startswith('/'):
            # 相对路径，需要相对于yaml文件所在目录
            train_list_path = yaml_path.parent / train_list
        else:
            train_list_path = Path(train_list) if train_list else None
        
        if train_list_path and train_list_path.exists():
            with open(train_list_path, 'r') as f:
                first_line = f.readline().strip()
            print(f"  第一张图片路径: {first_line}")
            
            # 推断labels路径
            if '/images/' in first_line:
                label_path = first_line.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.png', '.txt')
                label_file = Path(label_path)
                print(f"  对应labels路径: {label_path}")
                print(f"  labels文件存在: {'✅' if label_file.exists() else '❌'}")
                
                if label_file.exists():
                    # 检查这个label文件的内容
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    if lines:
                        first_bbox = lines[0].strip().split()
                        print(f"  第一个bbox: 类别{first_bbox[0] if first_bbox else 'N/A'}")
    else:
        print(f"\n❌ {yaml_file} 不存在")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)

print("""
如果发现labels路径不一致：
1. 确认正确的labels目录位置
2. 更新safe_vanilla.yaml中的train/val路径
3. 或者将正确的labels文件复制到当前使用的目录

如果本地(F:\PPE1\train\labels)有正确标注：
1. 将整个labels目录上传到远程服务器
2. 更新train_json.txt中的图片路径
3. 确保images和labels目录结构一致
""")

print("=" * 80)


"""
检查远程服务器上所有可能的labels目录
"""

from pathlib import Path
from collections import defaultdict

print("=" * 80)
print("🔍 检查远程服务器labels目录结构")
print("=" * 80)

# 检查所有可能的labels目录
possible_dirs = [
    Path('/root/autodl-tmp/calibration_dataset/train/labels'),
    Path('/root/autodl-tmp/calibration_dataset/train'),
    Path('/root/autodl-tmp/ultralytics-main/datasets/labels'),
    Path('/root/autodl-tmp/train/labels'),
    Path('/root/autodl-tmp/PPE1/train/labels'),
]

print("\n【扫描可能的labels目录】")
for dir_path in possible_dirs:
    if dir_path.exists():
        txt_files = list(dir_path.glob('*.txt'))
        print(f"✅ {dir_path}")
        print(f"   {len(txt_files)} 个.txt文件")
        
        # 快速统计前100个文件的类别
        if txt_files:
            class_count = defaultdict(int)
            for txt_file in txt_files[:100]:
                try:
                    with open(txt_file, 'r') as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) >= 5:
                                cls_id = int(parts[0])
                                class_count[cls_id] += 1
                except:
                    pass
            
            unique_classes = sorted(class_count.keys())
            print(f"   前100个文件包含类别: {unique_classes}")
            print(f"   类别数量: {len(unique_classes)}/8")
    else:
        print(f"❌ {dir_path} (不存在)")

print("\n" + "=" * 80)
print("🔍 检查safe.yaml和safe_vanilla.yaml中的路径")
print("=" * 80)

import yaml

yaml_files = [
    '/root/autodl-tmp/ultralytics-main/datasets/safe.yaml',
    '/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
]

for yaml_file in yaml_files:
    yaml_path = Path(yaml_file)
    if yaml_path.exists():
        print(f"\n【{yaml_path.name}】")
        with open(yaml_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        print(f"  train: {data.get('train', 'N/A')}")
        print(f"  val: {data.get('val', 'N/A')}")
        print(f"  nc: {data.get('nc', 'N/A')}")
        
        # 检查train路径指向的文件
        train_list = data.get('train', '')
        if train_list and not train_list.startswith('/'):
            # 相对路径，需要相对于yaml文件所在目录
            train_list_path = yaml_path.parent / train_list
        else:
            train_list_path = Path(train_list) if train_list else None
        
        if train_list_path and train_list_path.exists():
            with open(train_list_path, 'r') as f:
                first_line = f.readline().strip()
            print(f"  第一张图片路径: {first_line}")
            
            # 推断labels路径
            if '/images/' in first_line:
                label_path = first_line.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.png', '.txt')
                label_file = Path(label_path)
                print(f"  对应labels路径: {label_path}")
                print(f"  labels文件存在: {'✅' if label_file.exists() else '❌'}")
                
                if label_file.exists():
                    # 检查这个label文件的内容
                    with open(label_file, 'r') as f:
                        lines = f.readlines()
                    if lines:
                        first_bbox = lines[0].strip().split()
                        print(f"  第一个bbox: 类别{first_bbox[0] if first_bbox else 'N/A'}")
    else:
        print(f"\n❌ {yaml_file} 不存在")

print("\n" + "=" * 80)
print("📋 建议")
print("=" * 80)

print("""
如果发现labels路径不一致：
1. 确认正确的labels目录位置
2. 更新safe_vanilla.yaml中的train/val路径
3. 或者将正确的labels文件复制到当前使用的目录

如果本地(F:\PPE1\train\labels)有正确标注：
1. 将整个labels目录上传到远程服务器
2. 更新train_json.txt中的图片路径
3. 确保images和labels目录结构一致
""")

print("=" * 80)

