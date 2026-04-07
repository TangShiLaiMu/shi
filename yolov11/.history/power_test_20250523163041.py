import sys
sys.path.insert(0, 'ultralytics-main')  # 添加本地代码路径
from ultralytics import YOLO
#from ultralytics.nn.modules.network.global_state import global_state
from pathlib import Path
import torch
import os
import traceback # 用于打印详细错误
import contextlib

# --- 回调函数 (全部移除或注释掉) ---

# def preload_bboxes_after_setup(trainer):
#     """在预训练设置完成后调用，预加载所有边界框信息"""
#     print("回调: on_pretrain_routine_end - 预加载边界框信息...")
#     label_dir = r'C:/Users/Administrator/Desktop/ultralyticsmain/datasets/labels' # 标注目录
#     try:
#         print("--- 开始调试 trainer.train_loader --- ")
#         if hasattr(trainer, 'train_loader') and trainer.train_loader is not None:
#             print(f"trainer.train_loader 类型: {type(trainer.train_loader)}")
#             if hasattr(trainer.train_loader, 'dataset'):
#                 print(f"trainer.train_loader.dataset 类型: {type(trainer.train_loader.dataset)}")
#                 print(f"trainer.train_loader.dataset 属性: {dir(trainer.train_loader.dataset)}")
#                 im_files_found = hasattr(trainer.train_loader.dataset, 'im_files')
#                 print(f"trainer.train_loader.dataset 是否有 im_files: {im_files_found}")
#                 if im_files_found:
#                     print(f"trainer.train_loader.dataset.im_files 样本: {trainer.train_loader.dataset.im_files[:5]}") # 打印前5个
#             else:
#                 print("trainer.train_loader 没有 'dataset' 属性")
#         else:
#             print("trainer 对象没有 'train_loader' 属性或为 None")
#         print("--- 结束调试 trainer.train_loader ---")

#         # 尝试从 trainer.train_loader.dataset 获取 im_files
#         all_train_image_paths = None
#         if hasattr(trainer, 'train_loader') and /
#            hasattr(trainer.train_loader, 'dataset') and /
#            hasattr(trainer.train_loader.dataset, 'im_files'):
#             all_train_image_paths = trainer.train_loader.dataset.im_files

#         if all_train_image_paths:
#             if not all_train_image_paths:
#                 print("错误: 从 trainer.train_loader.dataset 获取的图像路径列表为空。")
#                 return

#             print(f"从 trainer.train_loader.dataset 获取到 {len(all_train_image_paths)} 个图像路径，开始预加载...")
#             # 确定设备
#             device = trainer.device if hasattr(trainer, 'device') else /
#                      (torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
#             # 调用 global_state 中的预加载方法
#             global_state.load_all_bboxes(label_dir, all_train_image_paths, device=device)
#         else:
#             print("错误: 无法从 trainer.train_loader.dataset 获取 im_files 列表。请检查回调时机或 Ultralytics 版本。")

#     except Exception as e:
#         print(f"在 preload_bboxes_after_setup 回调中发生错误: {e}")
#         traceback.print_exc() # 打印详细的回溯信息

# def set_current_image_id_on_batch_start(trainer):
#     """在每个训练批次开始时调用 - 设置当前图像ID"""
#     try:
#         print(">>> set_current_image_id_on_batch_start CALLED <<<") # 确认调用
#         if not trainer: return

#         # --- 重新加入检查和设置 ID 的逻辑 --- 
#         # 检查必要的信息是否存在
#         batch_ready = hasattr(trainer, 'batch') and trainer.batch is not None and 'batch_idx' in trainer.batch
#         im_files_ready = hasattr(trainer, 'train_loader') and /
#                          hasattr(trainer.train_loader, 'dataset') and /
#                          hasattr(trainer.train_loader.dataset, 'im_files')
#         
#         # --- 添加调试打印 ---
#         print(f"--- 调试 set_current_image_id (on_train_batch_start) ---")
#         print(f"batch_ready: {batch_ready}")
#         print(f"im_files_ready: {im_files_ready}")
#         # --- 调试结束 ---

#         if batch_ready and im_files_ready:
#             current_batch = trainer.batch
#             batch_idx = current_batch['batch_idx']
#             im_files = trainer.train_loader.dataset.im_files # 使用正确的路径获取 im_files

#             if len(batch_idx) > 0:
#                  idx_val = batch_idx[0]
#                  if isinstance(idx_val, torch.Tensor):
#                      idx_val = idx_val.item()
#                  
#                  # --- 添加调试打印 ---
#                  print(f"调试 (set_id): batch_idx[0] = {idx_val}")
#                  print(f"调试 (set_id): len(im_files) = {len(im_files)}")
#                  # --- 调试结束 ---

#                  # 使用正确的 im_files 列表进行边界检查
#                  if 0 <= idx_val < len(im_files):
#                      img_path = im_files[idx_val]
#                      image_id = Path(img_path).stem
#                      print(f"尝试存储ID: img_path='{img_path}', image_id='{image_id}'")
#                      global_state.store_feature('current_image_id', image_id)
#                  else:
#                      print(f"警告: (on_train_batch_start) 批次索引 {idx_val} 对于 im_files 列表 (长度 {len(im_files)}) 无效")
#                      global_state.store_feature('current_image_id', None)
#             else:
#                  print("警告: (on_train_batch_start) batch_idx 为空")
#                  global_state.store_feature('current_image_id', None)
#         else:
#              # 打印更详细的警告信息
#              warning_msg = "警告: 无法设置当前图像ID (on_train_batch_start)，缺少必要组件:"
#              if not batch_ready:
#                  reason = ""
#                  has_batch_attr = hasattr(trainer, 'batch')
#                  batch_content = trainer.batch if has_batch_attr else None
#                  batch_is_not_none = batch_content is not None
#                  if not has_batch_attr: reason = "[trainer 无 'batch' 属性]"
#                  elif not batch_is_not_none: reason = "[trainer.batch 为 None]"
#                  elif not isinstance(batch_content, dict): reason = f"[trainer.batch 类型错误: {type(batch_content)}]"
#                  elif 'batch_idx' not in batch_content: reason = "[trainer.batch 缺少 'batch_idx']"
#                  warning_msg += f" {reason}"
#              if not im_files_ready:
#                  warning_msg += " [im_files 未在 trainer.train_loader.dataset 中找到]"
#              print(warning_msg)

#     except Exception as e:
#         print(f"在 set_current_image_id_on_batch_start 回调中发生错误: {e}")
#         traceback.print_exc()

# def on_train_batch_end(trainer):
#     """在每个训练批次结束后调用"""
#     global_state.store_feature('current_image_id', None) # <--- 使用 store_feature 清除当前图像ID
#     # 边缘特征由其他逻辑管理，通常不在此清除
#     # bboxes 是预加载的，也不在此清除
#     # print("回调: on_train_batch_end - 清除当前图像ID") # 调试

# def test_on_train_batch_start_callback(trainer):
#     """测试 on_train_batch_start 是否被调用"""
#     print(">>> on_train_batch_start CALLED <<< ")
#     # 我们也可以在这里尝试访问 trainer 的属性，看看有什么
#     # print(f"on_train_batch_start: dir(trainer) = {dir(trainer)}")
#     # print(f"on_train_batch_start: trainer.args = {getattr(trainer, 'args', 'N/A')}")
#     # print(f"on_train_batch_start: trainer.batch = {getattr(trainer, 'batch', 'N/A')}")

# --- 主训练逻辑 ---
if __name__ == "__main__":
    model_path = "F:/yolov11/ultralytics-main/ultralytics/cfg/models/v8/yoloe-v8.yaml"
    data_yaml = "F:/yolov11/ultralytics-main/datasets/safe.yaml"
    epochs = 200
    batch_size = 4 # <--- 确保这里是 1

    # 加载模型
    model = YOLO(model_path)
    

    # ----------------------------------

    # 添加回调函数 (如果使用回调方案，在这里添加)
    # model.add_callback(...) 

    # 开始训练
    # YOLO的train方法会处理trainer和dataloader的初始化
    try:
        print("开始调用 model.train()...") 
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size, # <--- 使用 batch_size=1
            device=0, 
            workers=0
        )
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        traceback.print_exc()
