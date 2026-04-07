#!/usr/bin/env python3
"""
快速检查训练进度
"""
import os
import glob
import time

def find_latest_run():
    """找到最新的训练运行"""
    runs = glob.glob('runs/train/edgeaware_fourier_singlehead*')
    if not runs:
        return None
    return max(runs, key=os.path.getmtime)

def read_results(run_dir):
    """读取results.csv"""
    results_file = os.path.join(run_dir, 'results.csv')
    if not os.path.exists(results_file):
        return None
    
    with open(results_file, 'r') as f:
        lines = f.readlines()
    
    if len(lines) < 2:
        return None
    
    # 解析最后一行
    last_line = lines[-1].strip().split(',')
    headers = lines[0].strip().split(',')
    
    data = {}
    for i, h in enumerate(headers):
        h = h.strip()
        if i < len(last_line):
            try:
                data[h] = float(last_line[i])
            except:
                data[h] = last_line[i]
    
    return data

def main():
    print("=" * 80)
    print("🔍 Training Progress Monitor")
    print("=" * 80)
    
    run_dir = find_latest_run()
    if not run_dir:
        print("❌ 没有找到训练运行")
        return
    
    print(f"\n📁 监控目录: {run_dir}")
    print(f"⏰ 每5秒刷新一次，按 Ctrl+C 退出\n")
    
    try:
        while True:
            data = read_results(run_dir)
            if data:
                epoch = data.get('epoch', '?')
                train_loss = data.get('train/box_loss', 0) + data.get('train/cls_loss', 0) + data.get('train/dfl_loss', 0)
                precision = data.get('metrics/precision(B)', 0)
                recall = data.get('metrics/recall(B)', 0)
                map50 = data.get('metrics/mAP50(B)', 0)
                map50_95 = data.get('metrics/mAP50-95(B)', 0)
                
                print(f"\r📊 Epoch {epoch:>3} | Loss: {train_loss:>6.3f} | P: {precision:>5.3f} | R: {recall:>5.3f} | mAP50: {map50:>5.3f} | mAP50-95: {map50_95:>5.3f}", end='', flush=True)
            else:
                print("\r⏳ 等待结果文件...", end='', flush=True)
            
            time.sleep(5)
    except KeyboardInterrupt:
        print("\n\n✅ 监控已停止")

if __name__ == '__main__':
    main()

