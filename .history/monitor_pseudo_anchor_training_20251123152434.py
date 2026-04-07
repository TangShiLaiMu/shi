#!/usr/bin/env python3
"""
监控伪Anchor机制测试训练
快速检查训练是否按预期运行
"""

import os
import time
from pathlib import Path

def monitor_training():
    log_dir = Path("runs/train/pseudo_anchor_test_5ep")
    results_file = log_dir / "results.csv"
    
    print("="*80)
    print("🔍 监控伪Anchor机制测试训练")
    print("="*80)
    print(f"日志目录: {log_dir}")
    print(f"结果文件: {results_file}")
    print("="*80)
    
    if not log_dir.exists():
        print("⚠️ 训练目录尚未创建，等待训练启动...")
        while not log_dir.exists():
            time.sleep(2)
            print(".", end="", flush=True)
        print("\n✅ 训练目录已创建！")
    
    # 等待results.csv创建
    if not results_file.exists():
        print("\n⏳ 等待训练开始...")
        while not results_file.exists():
            time.sleep(2)
            print(".", end="", flush=True)
        print("\n✅ 训练已开始！")
    
    # 监控训练进度
    print("\n" + "="*80)
    print("📊 训练进度监控")
    print("="*80)
    print(f"{'Epoch':<8} {'Train/box':<12} {'Train/cls':<12} {'Train/dfl':<12} {'Val/mAP50':<12} {'Val/Recall':<12}")
    print("-"*80)
    
    last_line_count = 0
    while True:
        if results_file.exists():
            with open(results_file, 'r') as f:
                lines = f.readlines()
            
            if len(lines) > last_line_count:
                # 跳过header
                new_lines = lines[max(1, last_line_count):]
                
                for line in new_lines:
                    parts = line.strip().split(',')
                    if len(parts) >= 18 and parts[0].strip().isdigit():
                        epoch = parts[0].strip()
                        train_box = parts[6].strip()    # train/box_loss
                        train_cls = parts[7].strip()    # train/cls_loss
                        train_dfl = parts[8].strip()    # train/dfl_loss
                        
                        # Metrics通常在后面
                        val_map50 = parts[10].strip() if len(parts) > 10 else "N/A"    # metrics/mAP50(B)
                        val_recall = parts[12].strip() if len(parts) > 12 else "N/A"   # metrics/recall(B)
                        
                        print(f"{epoch:<8} {train_box:<12} {train_cls:<12} {train_dfl:<12} {val_map50:<12} {val_recall:<12}")
                
                last_line_count = len(lines)
        
        time.sleep(5)  # 每5秒检查一次
        
        # 检查是否完成（假设5 epochs）
        if last_line_count >= 6:  # header + 5 epochs
            print("\n" + "="*80)
            print("✅ 训练完成！")
            print("="*80)
            break

if __name__ == "__main__":
    try:
        monitor_training()
    except KeyboardInterrupt:
        print("\n\n⚠️ 监控中断")
    except Exception as e:
        print(f"\n\n❌ 监控出错: {e}")
        import traceback
        traceback.print_exc()

