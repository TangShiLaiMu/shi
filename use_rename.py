# 创建重命名器
from rename import FileRenamer
renamer = FileRenamer("C://Users//Administrator//Desktop//ultralytics-main//datasets\RANDOM2_labels")

# 执行重命名
renamer.rename_files(
    prefix="random_",        # 添加前缀
     # 添加后缀
    
    start_number=307         # 起始编号
)
