#!/usr/bin/env python3
"""
实时监控Fourier损失

用法:
    python monitor_fourier_loss.py
"""

import os
import time
import glob
from pathlib import Path

def find_latest_train_dir():
    """找到最新的训练目录"""
    train_dirs = glob.glob('runs/train/edgeaware_fourier_dualhead*')
    if not train_dirs:
        return None
    # 按修改时间排序，返回最新的
    latest = max(train_dirs, key=os.path.getmtime)
    return latest

def monitor_fourier_loss():
    """监控Fourier损失"""
    print("="*80)
    print("🔍 监控Fourier损失")
    print("="*80)
    
    train_dir = find_latest_train_dir()
    if not train_dir:
        print("❌ 未找到训练目录")
        return
    
    print(f"\n📂 训练目录: {train_dir}")
    
    # 检查results.csv
    results_csv = Path(train_dir) / 'results.csv'
    if results_csv.exists():
        print(f"\n✅ 找到results.csv")
        # 读取最后10行
        with open(results_csv, 'r') as f:
            lines = f.readlines()
        
        if len(lines) > 1:
            print(f"\n📊 训练进度（最后5个epoch）:")
            print("-"*80)
            # 打印header
            print(lines[0].strip())
            # 打印最后5行
            for line in lines[-5:]:
                print(line.strip())
            
            # 解析最新数据
            last_line = lines[-1].strip().split(',')
            if len(last_line) >= 8:
                try:
                    epoch = last_line[0].strip()
                    precision = float(last_line[4])
                    recall = float(last_line[5])
                    mAP50 = float(last_line[6])
                    
                    print("\n" + "="*80)
                    print(f"📈 当前状态（Epoch {epoch}）:")
                    print(f"   - Precision: {precision:.4f}")
                    print(f"   - Recall: {recall:.4f}")
                    print(f"   - mAP50: {mAP50:.4f}")
                    print("="*80)
                except:
                    pass
    else:
        print(f"\n⚠️ results.csv不存在")
    
    # 检查train.log
    train_log = Path(train_dir) / 'train.log'
    if train_log.exists():
        print(f"\n✅ 找到train.log")
        # 搜索Fourier相关日志
        with open(train_log, 'r', encoding='utf-8', errors='ignore') as f:
            lines = f.readlines()
        
        fourier_lines = [line for line in lines if 'Fourier' in line or 'fourier' in line]
        
        if fourier_lines:
            print(f"\n🔍 Fourier损失日志（最后10条）:")
            print("-"*80)
            for line in fourier_lines[-10:]:
                print(line.strip())
        else:
            print(f"\n⚠️ train.log中没有Fourier相关日志")
            print(f"\n这可能意味着:")
            print(f"   1. 损失监控打印语句未生效")
            print(f"   2. Fourier损失计算出错（返回0）")
            print(f"   3. FTInfer模块未正确初始化")
    else:
        print(f"\n⚠️ train.log不存在（可能训练刚开始）")
    
    # 检查权重文件
    weights_dir = Path(train_dir) / 'weights'
    if weights_dir.exists():
        weights = list(weights_dir.glob('*.pt'))
        if weights:
            print(f"\n✅ 找到{len(weights)}个权重文件:")
            for w in weights:
                size_mb = w.stat().st_size / (1024*1024)
                print(f"   - {w.name}: {size_mb:.1f} MB")
        else:
            print(f"\n⚠️ weights目录存在但为空（训练刚开始）")
    else:
        print(f"\n⚠️ weights目录不存在（训练刚开始）")
    
    print("\n" + "="*80)
    print("提示:")
    print("  - 如果没有Fourier日志，说明损失监控未启用")
    print("  - 可以通过results.csv监控训练进度")
    print("  - Fourier损失可能在代码中被计算但未打印")
    print("="*80)

if __name__ == '__main__':
    monitor_fourier_loss()

