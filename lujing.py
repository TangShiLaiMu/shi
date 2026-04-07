from rename import FileRenamer
import os

# 创建一个函数来获取文件的绝对路径
def get_absolute_paths(folder_path):
    """
    获取文件夹中所有文件的绝对路径
    
    参数:
    folder_path: 要扫描的文件夹路径
    """
    absolute_paths = []
    
    # 遍历文件夹
    for root, dirs, files in os.walk(folder_path):
        for file in files:
            # 获取文件的绝对路径，使用正斜杠
            abs_path = os.path.abspath(os.path.join(root, file)).replace('\\', '/')
            absolute_paths.append(abs_path)
    
    # 按照文件名中的数字进行自然排序
    def get_number(path):
        filename = os.path.basename(path)
        numbers = ''.join(filter(str.isdigit, filename))
        return int(numbers) if numbers else 0
    
    return sorted(absolute_paths, key=get_number)

# 将路径保存到文本文件
def save_paths_to_file(paths, output_file):
    """
    将路径列表保存到文本文件
    
    参数:
    paths: 路径列表
    output_file: 输出文件路径
    """
    with open(output_file, 'w', encoding='utf-8') as f:
        for path in paths:
            f.write(path + '\n')

# 使用示例
if __name__ == "__main__":
    # 指定要扫描的文件夹
    source_folder = "C:/Users/Administrator/Desktop/ultralytics-main/datasets/RANDOM2"
    # 指定输出文件的路径
    output_file = "C:/Users/Administrator/Desktop/ultralytics-main/datasets/file_paths.txt"
    
    # 获取所有文件的绝对路径
    paths = get_absolute_paths(source_folder)
    
    # 保存路径到文件
    save_paths_to_file(paths, output_file)
    
    # 打印结果
    print(f"共找到 {len(paths)} 个文件")
    print(f"路径已保存到: {output_file}")
    
    # 打印前几个路径作为示例
    print("\n示例路径:")
    for path in paths[:5]:
        print(path)