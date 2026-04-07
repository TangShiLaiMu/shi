import os
import shutil
import yaml
import csv
import re
from pathlib import Path

def process_folder(root_dir):
    for subfolder in os.listdir(root_dir):
        if not subfolder.startswith('exp'):
            continue
        
        full_path = os.path.join(root_dir, subfolder)
        if not os.path.isdir(full_path):
            continue
        
        weights_path = os.path.join(full_path, 'weights', 'best.pt')
        weights_path_last = os.path.join(full_path, 'weights', 'last.pt')
        if not os.path.isfile(weights_path) and not os.path.isfile(weights_path_last):
            print(f"删除 {full_path}，因为没有best.pt or last.pt")
            shutil.rmtree(full_path)
            continue

        opt_path = os.path.join(full_path, 'opt.yaml')
        results_path = os.path.join(full_path, 'results.csv')
        if not os.path.isfile(opt_path) or not os.path.isfile(results_path):
            print(f"删除 {full_path}，因为缺少 opt.yaml 或 results.csv")
            shutil.rmtree(full_path)
            continue

        # 读取 opt.yaml
        with open(opt_path, 'r') as f:
            opt = yaml.safe_load(f)
        data_str = Path(opt.get('data', 'unknown')).stem
        cfg_str = Path(opt.get('cfg', 'unknown')).stem
        bs = opt.get('batch_size', 'unknown')
        bs_str = f'bs{bs}'
        # 读取 imgsz 的两个数字
        imgsz = opt.get('imgsz', [])  # 提供默认值以防缺失
        imgsz_str = f'-{imgsz}x{imgsz}' if isinstance(imgsz,int) else (f'-{imgsz[1]}x{imgsz[0]}' if len(imgsz)>0 else '')

        # 读取 results.csv
        with open(results_path, 'r', newline='') as f:
            reader = list(csv.DictReader(f))
            if not reader:
                print(f"删除 {full_path}，因为 results.csv 是空的")
                shutil.rmtree(full_path)
                continue
            # 清洗每一行的 key，移除字段名前后的空格
            reader_cleaned = [
                {k.strip(): v for k, v in row.items()}
                for row in reader
            ]
            try:
                # 找到 metrics/mAP_0.5 最大值所在的行
                best_row = max(reader_cleaned, key=lambda r: float(r.get('metrics/mAP_0.5', 0)))
                v1 = f"{float(best_row['metrics/mAP_0.5']):.3f}"
                v2 = f"{float(best_row['metrics/mAP_0.5:0.95']):.3f}"
                epo = reader_cleaned[-1]['epoch'].strip()
            except Exception as e:
                print(f"删除 {full_path}，因为 results.csv 解析失败: {e}")
                shutil.rmtree(full_path)
                continue

        # 提取 count
        match = re.match(r'exp(\d+)$', subfolder)
        count_str = f'-{match.group(1)}' if match else ''

        # 构建新文件夹名
        folder_str = f'{data_str}-{cfg_str}-{bs_str}-{v1}-{v2}-epo{epo}{imgsz_str}{count_str}'
        new_folder_path = os.path.join(root_dir, folder_str)

        try:
            os.rename(full_path, new_folder_path)
            print(f"重命名 {subfolder} 为 {folder_str}")
        except Exception as e:
            print(f"重命名失败：{e}")

if __name__ == '__main__':
    root_directory = 'runs/train'  # <<< 修改为你的根目录路径
    process_folder(root_directory)
