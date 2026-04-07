"""
查找所有ft_coeffs.npy文件的位置
"""

import os
import subprocess
from pathlib import Path

def find_ft_coeffs_files():
    """查找ft_coeffs文件"""
    
    print("="*80)
    print("🔍 搜索ft_coeffs.npy文件")
    print("="*80)
    
    # 方法1：使用find命令（Linux）
    print("\n方法1：使用find命令搜索...")
    try:
        result = subprocess.run(
            ['find', '/root/autodl-tmp', '-name', '*.npy', '-path', '*/ft_coeffs/*'],
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0 and result.stdout.strip():
            files = result.stdout.strip().split('\n')
            print(f"✅ 找到 {len(files)} 个ft_coeffs文件")
            print("\n前10个文件路径：")
            for i, f in enumerate(files[:10]):
                print(f"  {i+1}. {f}")
            
            if len(files) > 10:
                print(f"  ... 还有 {len(files)-10} 个文件")
            
            # 提取目录路径
            if files:
                first_dir = str(Path(files[0]).parent)
                print(f"\n💡 ft_coeffs目录: {first_dir}")
                return first_dir, files
        else:
            print("⚠️  未找到任何ft_coeffs文件")
    
    except Exception as e:
        print(f"❌ find命令失败: {e}")
    
    # 方法2：检查常见目录
    print("\n方法2：检查常见目录...")
    common_paths = [
        '/root/autodl-tmp/calibration_dataset/train/ft_coeffs',
        '/root/autodl-tmp/calibration_dataset/valid/ft_coeffs',
        '/root/autodl-tmp/calibration_dataset/ft_coeffs',
        '/root/autodl-tmp/datasets/calibration_dataset/train/ft_coeffs',
        '/root/autodl-tmp/datasets/calibration_dataset/valid/ft_coeffs',
        'datasets/calibration_dataset/train/ft_coeffs',
        'datasets/calibration_dataset/valid/ft_coeffs',
    ]
    
    for path in common_paths:
        if os.path.exists(path):
            npy_files = list(Path(path).glob('*.npy'))
            if npy_files:
                print(f"✅ 找到目录: {path} ({len(npy_files)} 个文件)")
                return path, [str(f) for f in npy_files]
            else:
                print(f"⚠️  目录存在但为空: {path}")
        else:
            print(f"❌ 目录不存在: {path}")
    
    # 方法3：检查训练配置文件
    print("\n方法3：从训练配置推断...")
    config_files = [
        'train_edgeaware_fourier_dualhead.py',
        'ultralytics/cfg/default.yaml',
    ]
    
    for config_file in config_files:
        if os.path.exists(config_file):
            with open(config_file, 'r') as f:
                content = f.read()
                # 查找数据集路径
                if 'data=' in content or 'data:' in content:
                    print(f"📄 检查配置文件: {config_file}")
                    lines = [l for l in content.split('\n') if 'data' in l.lower()]
                    for line in lines[:5]:
                        print(f"   {line.strip()}")
    
    # 方法4：使用Python递归搜索（较慢）
    print("\n方法4：Python递归搜索（可能较慢）...")
    print("   搜索 /root/autodl-tmp ...")
    
    found_files = []
    search_root = Path('/root/autodl-tmp')
    
    try:
        for root, dirs, files in os.walk(search_root):
            # 跳过一些无关目录加速搜索
            dirs[:] = [d for d in dirs if d not in ['.git', '__pycache__', 'runs', 'weights']]
            
            if 'ft_coeffs' in root:
                npy_files = [f for f in files if f.endswith('.npy')]
                if npy_files:
                    print(f"✅ 找到: {root} ({len(npy_files)} 个文件)")
                    found_files.extend([os.path.join(root, f) for f in npy_files])
                    
                    if len(found_files) >= 5:
                        # 找到足够的文件，提前退出
                        break
        
        if found_files:
            print(f"\n✅ 总共找到 {len(found_files)} 个文件")
            return str(Path(found_files[0]).parent), found_files
    
    except Exception as e:
        print(f"❌ 搜索失败: {e}")
    
    # 方法5：检查batch数据
    print("\n方法5：检查训练日志的数据加载路径...")
    log_files = [
        'runs/train/edgeaware_fourier34/train.log',
        'train_output.log',
        'train.log',
    ]
    
    for log_file in log_files:
        if os.path.exists(log_file):
            print(f"📄 检查日志: {log_file}")
            with open(log_file, 'r') as f:
                lines = f.readlines()
                for line in lines[:100]:  # 只检查前100行
                    if 'ft_coeffs' in line.lower() or 'dataset' in line.lower():
                        print(f"   {line.strip()}")
    
    print("\n" + "="*80)
    print("❌ 未找到ft_coeffs文件")
    print("="*80)
    
    print("\n💡 建议：")
    print("1. 检查数据集是否正确准备（是否运行过预处理脚本）")
    print("2. 确认训练使用的数据集路径")
    print("3. 检查ft_coeffs是否存储在其他格式（如.pt, .pkl）")
    
    return None, []

if __name__ == '__main__':
    ft_dir, files = find_ft_coeffs_files()
    
    if ft_dir and files:
        print("\n" + "="*80)
        print("🎯 找到ft_coeffs文件！")
        print("="*80)
        print(f"\n目录: {ft_dir}")
        print(f"文件数: {len(files)}")
        print(f"\n更新check_ft_coeffs_coordinates.py的搜索路径为:")
        print(f"  '{ft_dir}/*.npy'")

