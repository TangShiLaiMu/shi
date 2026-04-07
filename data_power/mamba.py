import os
import shutil
from pathlib import Path

def copy_matching_labels():
    # 路径设置
    random_folder = Path("datasets/RANDOM2")
    labels_folder = Path("datasets/labels")
    # 创建新的目标文件夹
    target_folder = Path("datasets/RANDOM2_labels")
    
    # 确保文件夹存在
    if not random_folder.exists():
        print(f"错误：{random_folder} 文件夹不存在")
        return
    
    if not labels_folder.exists():
        print(f"错误：{labels_folder} 文件夹不存在")
        return
    
    # 创建目标文件夹（如果不存在）
    if not target_folder.exists():
        target_folder.mkdir(parents=True)
        print(f"已创建目标文件夹: {target_folder}")
    
    # 计数器
    found_count = 0
    not_found_count = 0
    
    # 获取RANDOM文件夹中所有文件
    for file_path in random_folder.glob('*.*'):
        # 跳过非图像文件和已有的txt文件
        if file_path.suffix.lower() in ['.txt']:
            continue
            
        # 获取文件名（不带扩展名）
        base_name = file_path.stem
        
        # 在labels文件夹中查找对应的txt文件
        txt_file = labels_folder / f"{base_name}.txt"
        
        if txt_file.exists():
            # 复制txt文件到新的目标文件夹
            dest_file = target_folder / f"{base_name}.txt"
            shutil.copy2(txt_file, dest_file)
            print(f"已复制: {base_name}.txt 到 {target_folder}")
            found_count += 1
        else:
            print(f"未找到: {base_name}.txt")
            not_found_count += 1
    
    print(f"\n复制完成! 总计: {found_count} 个文件已复制到 {target_folder}, {not_found_count} 个文件未找到")

if __name__ == "__main__":
    copy_matching_labels()
