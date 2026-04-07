import os
import shutil

class FileRenamer:
    def __init__(self, folder_path):
        """
        初始化文件重命名器
        
        参数:
        folder_path: 要处理的文件夹路径
        """
        self.folder_path = folder_path
        
    def rename_files(self, prefix='', suffix='', new_extension=None, start_number=1):
        """
        重命名文件夹中的文件
        
        参数:
        prefix: 文件名前缀
        suffix: 文件名后缀
        new_extension: 新的文件扩展名（不包含点号）
        start_number: 起始编号
        """
        # 确保文件夹存在
        if not os.path.exists(self.folder_path):
            print(f"文件夹不存在: {self.folder_path}")
            return
        
        # 获取文件夹中的所有文件
        files = [f for f in os.listdir(self.folder_path) if os.path.isfile(os.path.join(self.folder_path, f))]
        
        # 记录重命名操作
        renamed_count = 0
        
        # 处理每个文件
        for index, old_filename in enumerate(files, start=start_number):
            # 分离文件名和扩展名
            old_name, old_ext = os.path.splitext(old_filename)
            
            # 构建新文件名
            new_name = f"{prefix}{index}{suffix}"
            
            # 确定新的扩展名
            new_ext = f".{new_extension}" if new_extension else old_ext
            
            # 完整的新文件名
            new_filename = new_name + new_ext
            
            # 构建完整路径
            old_path = os.path.join(self.folder_path, old_filename)
            new_path = os.path.join(self.folder_path, new_filename)
            
            try:
                # 如果新文件名已存在，添加数字后缀
                counter = 1
                while os.path.exists(new_path):
                    temp_name = f"{new_name}_{counter}{new_ext}"
                    new_path = os.path.join(self.folder_path, temp_name)
                    counter += 1
                
                # 重命名文件
                shutil.move(old_path, new_path)
                renamed_count += 1
                print(f"已重命名: {old_filename} -> {os.path.basename(new_path)}")
                
            except Exception as e:
                print(f"重命名文件 {old_filename} 时出错: {str(e)}")
        
        print(f"\n完成! 共重命名 {renamed_count} 个文件。")
    
    def preview_rename(self, prefix='', suffix='', new_extension=None, start_number=1):
        """
        预览重命名结果，但不实际执行重命名
        """
        if not os.path.exists(self.folder_path):
            print(f"文件夹不存在: {self.folder_path}")
            return
        
        files = [f for f in os.listdir(self.folder_path) if os.path.isfile(os.path.join(self.folder_path, f))]
        
        print("\n预览重命名结果:")
        print("-" * 50)
        
        for index, old_filename in enumerate(files, start=start_number):
            old_name, old_ext = os.path.splitext(old_filename)
            new_name = f"{prefix}{index}{suffix}"
            new_ext = f".{new_extension}" if new_extension else old_ext
            new_filename = new_name + new_ext
            
            print(f"{old_filename} -> {new_filename}")
        
        print("-" * 50)
        print(f"总计 {len(files)} 个文件将被重命名")

# 使用示例
if __name__ == "__main__":
    # 创建重命名器实例
    renamer = FileRenamer("F:\\Random-Erasing\\Random-Erasing-master\\datasets\\images")
    
    # 预览重命名结果
    renamer.preview_rename(
        prefix="image_",      # 文件名前缀
        suffix="_processed",  # 文件名后缀
        new_extension="png",  # 新的扩展名
        start_number=1        # 起始编号
    )
    
    # 询问用户是否继续
    response = input("\n是否执行重命名操作？(y/n): ")
    if response.lower() == 'y':
        # 执行重命名
        renamer.rename_files(
            prefix="image_",
            suffix="_processed",
            new_extension="png",
            start_number=1
        )
    else:
        print("操作已取消")
