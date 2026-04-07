#!/usr/bin/env python3
"""检查EdgeAware依赖文件是否存在"""

from pathlib import Path

print("=" * 80)
print("🔍 检查EdgeAware依赖文件")
print("=" * 80)

base_dir = Path('/root/autodl-tmp/ultralytics-main')
backup_dir = base_dir / 'edgeaware_backup_complete'

# 需要检查的文件
files_to_check = [
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/network/model3.py',
    'ultralytics/nn/modules/network/Filter.py',
    'ultralytics/nn/modules/network/edge_fusion.py',
    'ultralytics/nn/modules/network/fourier_edge_generator.py',
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

print("\n📂 当前代码库:")
for file_path in files_to_check:
    full_path = base_dir / file_path
    status = "✅" if full_path.exists() else "❌"
    print(f"  {status} {file_path}")

print("\n📦 备份目录:")
if backup_dir.exists():
    for file_path in files_to_check:
        full_path = backup_dir / file_path
        status = "✅" if full_path.exists() else "❌"
        print(f"  {status} {file_path}")
else:
    print("  ⚠️  备份目录不存在")

# 检查是否有其他备份
print("\n🔍 查找其他可能的备份:")
for backup_name in ['edgeaware_backup', 'backup', 'edgeaware_modules']:
    backup_path = base_dir / backup_name
    if backup_path.exists():
        model_py = backup_path / 'ultralytics/nn/modules/model.py'
        status = "✅ 找到model.py" if model_py.exists() else "❌ 无model.py"
        print(f"  {backup_name}: {status}")

# 在network目录中查找
print("\n🔍 检查network目录内容:")
network_dir = base_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  找到 {len(files)} 个Python文件:")
    for f in sorted(files):
        print(f"    - {f.name}")
else:
    print("  ❌ network目录不存在")

print("\n" + "=" * 80)

"""检查EdgeAware依赖文件是否存在"""

from pathlib import Path

print("=" * 80)
print("🔍 检查EdgeAware依赖文件")
print("=" * 80)

base_dir = Path('/root/autodl-tmp/ultralytics-main')
backup_dir = base_dir / 'edgeaware_backup_complete'

# 需要检查的文件
files_to_check = [
    'ultralytics/nn/modules/model.py',
    'ultralytics/nn/modules/network/model3.py',
    'ultralytics/nn/modules/network/Filter.py',
    'ultralytics/nn/modules/network/edge_fusion.py',
    'ultralytics/nn/modules/network/fourier_edge_generator.py',
    'ultralytics/nn/modules/fourier_fitting.py',
    'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml',
]

print("\n📂 当前代码库:")
for file_path in files_to_check:
    full_path = base_dir / file_path
    status = "✅" if full_path.exists() else "❌"
    print(f"  {status} {file_path}")

print("\n📦 备份目录:")
if backup_dir.exists():
    for file_path in files_to_check:
        full_path = backup_dir / file_path
        status = "✅" if full_path.exists() else "❌"
        print(f"  {status} {file_path}")
else:
    print("  ⚠️  备份目录不存在")

# 检查是否有其他备份
print("\n🔍 查找其他可能的备份:")
for backup_name in ['edgeaware_backup', 'backup', 'edgeaware_modules']:
    backup_path = base_dir / backup_name
    if backup_path.exists():
        model_py = backup_path / 'ultralytics/nn/modules/model.py'
        status = "✅ 找到model.py" if model_py.exists() else "❌ 无model.py"
        print(f"  {backup_name}: {status}")

# 在network目录中查找
print("\n🔍 检查network目录内容:")
network_dir = base_dir / 'ultralytics/nn/modules/network'
if network_dir.exists():
    files = list(network_dir.glob('*.py'))
    print(f"  找到 {len(files)} 个Python文件:")
    for f in sorted(files):
        print(f"    - {f.name}")
else:
    print("  ❌ network目录不存在")

print("\n" + "=" * 80)

