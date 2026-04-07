from ultralytics import YOLO
import sys
from ultralytics.nn.modules.network.global_state import global_state
from pathlib import Path
import torch
import torch.nn.functional as F
import os
import traceback # 用于打印详细错误
import contextlib

print("=== 使用新的Sobel+注意力+傅里叶级数边缘特征处理流程 ===")
print("- 不再依赖掩膜和预加载边界框")
print("- 自动进行全局边缘检测和傅里叶级数拟合")
print("- 简化的回调函数和状态管理")

# --- 回调函数 ---

def setup_fourier_edge_processing(trainer):
    """初始化傅里叶边缘特征处理器 - 新的处理流程不需要预加载边界框"""
    print("\n--- 回调: on_pretrain_routine_end - 初始化傅里叶边缘特征处理 ---")
    try:
        # 检查数据集信息（仅用于日志）
        if hasattr(trainer, 'train_loader') and \
           hasattr(trainer.train_loader, 'dataset') and \
           hasattr(trainer.train_loader.dataset, 'im_files'):
            all_train_image_paths = trainer.train_loader.dataset.im_files
            print(f"训练数据集包含 {len(all_train_image_paths)} 个图像")
            
            # 检查标签类型（信息展示）
            try:
                ds = trainer.train_loader.dataset
                if hasattr(ds, 'lb_files'):
                    lb_files = getattr(ds, 'lb_files')
                    ft_count = sum(1 for p in lb_files if isinstance(p, (str,)) and p.lower().endswith('.ft'))
                    txt_count = sum(1 for p in lb_files if isinstance(p, (str,)) and p.lower().endswith('.txt'))
                    print(f"[数据集检查] .txt 标签: {txt_count}, .ft 标签: {ft_count}")
                    if ft_count > 0:
                        print("[信息] 检测到 .ft 标签文件，但新的处理流程不依赖预加载的边界框")
            except Exception:
                pass
        
        # 清理全局状态，为新的处理流程做准备
        global_state.clear_all_features()
        print("[傅里叶边缘处理] 全局状态已清理，准备使用新的边缘特征处理流程")
        print("[傅里叶边缘处理] 新流程将自动进行：Sobel边缘检测 → 注意力机制 → 傅里叶级数拟合")
        
    except Exception as e:
        print(f"在 setup_fourier_edge_processing 回调中发生错误: {e}")
        traceback.print_exc()
    print("--- 回调: on_pretrain_routine_end - 傅里叶边缘特征处理初始化完成 ---")

def set_batch_info_for_fourier_processing(trainer):
    """简化的批次信息设置 - 为傅里叶边缘处理提供必要信息"""
    try:
        # 获取batch信息
        batch = getattr(trainer, 'batch', None) or getattr(trainer, 'current_batch', None)
        
        if isinstance(batch, dict) and 'batch_idx' in batch:
            batch_idx = batch['batch_idx']
            
            # 获取图像文件信息（用于调试和日志）
            if hasattr(trainer, 'train_loader') and \
               hasattr(trainer.train_loader, 'dataset') and \
               hasattr(trainer.train_loader.dataset, 'im_files'):
                im_files = trainer.train_loader.dataset.im_files
                batch_im_files = []
                
                for idx in batch_idx:
                    idx_val = idx.item() if isinstance(idx, torch.Tensor) else idx
                    if 0 <= idx_val < len(im_files):
                        img_path = im_files[idx_val]
                        image_id = Path(img_path).stem
                        batch_im_files.append(image_id)
                
                if batch_im_files:
                    # 仅存储用于调试的图像ID信息
                    global_state.store_feature('current_batch_im_files', batch_im_files)
                    global_state.store_feature('current_image_id', batch_im_files[0])
                    # print(f"[傅里叶处理] 当前批次图像: {batch_im_files[:3]}...")  # 仅显示前3个
                else:
                    global_state.store_feature('current_batch_im_files', None)
                    global_state.store_feature('current_image_id', None)
            else:
                global_state.store_feature('current_batch_im_files', None)
                global_state.store_feature('current_image_id', None)
        else:
            # 批次信息不可用时清理
            global_state.store_feature('current_batch_im_files', None)
            global_state.store_feature('current_image_id', None)
            
    except Exception as e:
        print(f"在 set_batch_info_for_fourier_processing 回调中发生错误: {e}")
        # 出错时清理状态
        global_state.store_feature('current_batch_im_files', None)
        global_state.store_feature('current_image_id', None)

def validate_labels_on_train_batch_start(trainer, batch=None):
    """训练批次开始：校验标签合法性，定位越界类别与非法框并打印对应图像文件名。"""
    try:
        b = batch or getattr(trainer, 'batch', None) or getattr(trainer, 'current_batch', None)
        if not isinstance(b, dict):
            return
        cls_t = b.get('cls', None)
        bboxes = b.get('bboxes', None)
        batch_idx = b.get('batch_idx', None)
        if cls_t is None or bboxes is None or batch_idx is None:
            return
        if not (hasattr(trainer, 'train_loader') and hasattr(trainer.train_loader, 'dataset') and hasattr(trainer.train_loader.dataset, 'im_files')):
            return
        im_files = trainer.train_loader.dataset.im_files
        try:
            nc = int(getattr(getattr(trainer, 'model', None), 'nc', 1))
        except Exception:
            nc = 1

        # 类别越界检查
        bad_mask_cls_low = (cls_t < 0)
        bad_mask_cls_high = (cls_t >= nc)
        if bad_mask_cls_low.any() or bad_mask_cls_high.any():
            bad_idx = (bad_mask_cls_low | bad_mask_cls_high).nonzero(as_tuple=False).squeeze(-1)
            print(f"[LabelCheck] 发现越界类别 (nc={nc})，总数: {bad_idx.numel()}")
            # 打印对应图像
            try:
                for i in bad_idx[:10]:
                    bi = int(batch_idx[int(i)].item()) if hasattr(batch_idx[int(i)], 'item') else int(batch_idx[int(i)])
                    if 0 <= bi < len(im_files):
                        print(f"[LabelCheck] 越界类别样本: file={im_files[bi]}, cls={float(cls_t[int(i)].item())}")
            except Exception:
                pass
            # 直接抛错，阻止继续触发 CUDA 断言
            raise RuntimeError("检测到越界类别，请修正标签或调整 nc")

        # 框范围检查 (x,y,w,h in (0,1])
        if isinstance(bboxes, torch.Tensor) and bboxes.numel() > 0 and bboxes.shape[-1] >= 4:
            x, y, w, h = bboxes[:, 0], bboxes[:, 1], bboxes[:, 2], bboxes[:, 3]
            ok = (x > 0) & (x <= 1) & (y > 0) & (y <= 1) & (w > 0) & (w <= 1) & (h > 0) & (h <= 1)
            if (~ok).any():
                bad_idx = (~ok).nonzero(as_tuple=False).squeeze(-1)
                print(f"[LabelCheck] 发现越界/非法框，总数: {bad_idx.numel()}")
                try:
                    for i in bad_idx[:10]:
                        bi = int(batch_idx[int(i)].item()) if hasattr(batch_idx[int(i)], 'item') else int(batch_idx[int(i)])
                        if 0 <= bi < len(im_files):
                            bb = bboxes[int(i)].tolist()[:4]
                            print(f"[LabelCheck] 非法框样本: file={im_files[bi]}, bbox={bb}")
                except Exception:
                    pass
                raise RuntimeError("检测到越界/非法框，请修正标签坐标为归一化(0,1]")
    except Exception as e:
        print(f"[Callback] validate_labels_on_train_batch_start error: {e}")
        raise
# 注意：新的傅里叶边缘处理流程不再需要掩膜处理
# 以下函数已被新的自动化边缘特征处理流程取代

def log_fourier_processing_status(trainer, batch=None):
    """记录傅里叶边缘处理状态 - 用于验证阶段的信息展示"""
    try:
        # 检查是否有傅里叶系数被生成
        fourier_coeffs = global_state.get_feature('fourier_coeffs')
        edge_features = global_state.get_edge_features()
        
        if fourier_coeffs is not None:
            print(f"[傅里叶处理][验证] 检测到 {len(fourier_coeffs)} 个傅里叶系数组")
        if edge_features is not None:
            print(f"[傅里叶处理][验证] 边缘特征形状: {edge_features.shape}")
        
        # 验证阶段不使用复杂的边缘特征处理，确保清理状态
        global_state.store_feature('fourier_coeffs', None)
        
    except Exception as e:
        print(f"[回调] log_fourier_processing_status 错误: {e}")


def on_batch_end_clear(trainer):
    """在每个批次结束后（训练/验证）清理批次相关的全局状态，适应新的傅里叶处理流程。"""
    # 清理批次相关信息
    global_state.store_feature('current_batch_im_files', None)
    global_state.store_feature('current_image_id', None)
    
    # 清理傅里叶处理相关状态
    global_state.store_feature('fourier_coeffs', None)
    
    try:
        # 清理边缘特征
        global_state.clear_edge_features()
    except Exception:
        pass
    
    # 注意：不再清理 current_batch_norm_bboxes 和 current_batch_masks，
    # 因为新的处理流程不依赖这些预处理数据



# --- 主训练逻辑 ---
if __name__ == "__main__":
    model_path = "C:/Users/Administrator/Desktop/ultralytics-main/ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
    data_yaml = "C:/Users/Administrator/Desktop/ultralytics-main/datasets/safe.yaml"
    epochs = 200
    batch_size = 4

    # 加载模型
    model = YOLO(model_path)
    
    # 回调注册 - 适应新的Sobel+注意力+傅里叶级数边缘特征处理流程
    print("\n=== 注册训练回调函数 ===")
    
    # 1) 预训练流程结束后初始化傅里叶边缘处理
    model.add_callback('on_pretrain_routine_end', setup_fourier_edge_processing)
    print("✓ 注册预训练完成回调：傅里叶边缘处理初始化")
    
    # 2) 训练批次开始：设置批次信息（简化版，仅用于日志）
    model.add_callback('on_train_batch_start', set_batch_info_for_fourier_processing)
    print("✓ 注册训练批次开始回调：批次信息设置")
    
    # 3) 训练批次开始：校验标签合法性，提前阻止CUDA断言
    model.add_callback('on_train_batch_start', validate_labels_on_train_batch_start)
    print("✓ 注册标签验证回调：防止CUDA错误")
    
    # 4) 验证批次开始：记录傅里叶处理状态
    model.add_callback('on_val_batch_start', log_fourier_processing_status)
    print("✓ 注册验证批次开始回调：傅里叶处理状态记录")
    
    # 5) 批次结束后清理状态
    model.add_callback('on_train_batch_end', on_batch_end_clear)
    model.add_callback('on_val_batch_end', on_batch_end_clear)
    print("✓ 注册批次结束回调：状态清理")
    
    print("=== 回调函数注册完成 ===\n")
    

    # 开始训练 - 使用新的傅里叶边缘特征处理流程
    try:
        print("=== 开始使用Sobel+注意力+傅里叶级数边缘特征处理的训练 ===")
        print("- 自动进行全局边缘检测")
        print("- 注意力机制筛选重要边缘区域") 
        print("- 傅里叶级数拟合边缘特征")
        print("- 与传统GSCNN特征融合")
        print()
        
        results = model.train(
            data=data_yaml,
            epochs=epochs,
            batch=batch_size,
            device=0, 
            workers=4,
            lr0=0.01,
            lrf=0.01,
            warmup_epochs=3,
            warmup_momentum=0.8,
            warmup_bias_lr=0.1
        )
        
        print("=== 训练完成 ===")
        print(f"训练结果: {results}")
        
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        traceback.print_exc()
        print("\n=== 错误分析 ===")
        print("如果遇到CUDA错误，可能的原因：")
        print("1. 检查标签文件中的类别ID是否在 [0, nc-1] 范围内")
        print("2. 检查边界框坐标是否归一化到 (0, 1] 范围")
        print("3. 检查GPU内存是否足够")
        print("4. 新的傅里叶处理流程是否与数据格式兼容")
