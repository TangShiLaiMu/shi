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

def preload_bboxes_after_setup(trainer):
    """在预训练设置完成后调用，预加载所有边界框信息"""
    print("\n--- 回调: on_pretrain_routine_end - 预加载边界框信息开始 ---")
    label_dir = r'C:\Users\Administrator\Desktop\ultralytics-main\datasets\labels' # 标注目录
    print(f"指定的标签目录: {label_dir}")
    try:
        # 尝试从 trainer.train_loader.dataset 获取 im_files
        all_train_image_paths = None
        if hasattr(trainer, 'train_loader') and \
           hasattr(trainer.train_loader, 'dataset') and \
           hasattr(trainer.train_loader.dataset, 'im_files'):
            all_train_image_paths = trainer.train_loader.dataset.im_files
            print(f"从 trainer.train_loader.dataset 获取到 {len(all_train_image_paths)} 个图像路径")
            if len(all_train_image_paths) > 0:
                print(f"图像路径样本 (前5个): {all_train_image_paths[:5]}")
            # 调试：检查标签文件是否包含 .ft 扩展
            try:
                ds = trainer.train_loader.dataset
                if hasattr(ds, 'lb_files'):
                    lb_files = getattr(ds, 'lb_files')
                    print(f"检测到 {len(lb_files)} 个标签文件，示例(前5个): {lb_files[:5]}")
                    ft_count = sum(1 for p in lb_files if isinstance(p, (str,)) and p.lower().endswith('.ft'))
                    txt_count = sum(1 for p in lb_files if isinstance(p, (str,)) and p.lower().endswith('.txt'))
                    print(f"[数据加载器检查] .txt 标签数: {txt_count}, .ft 标签数: {ft_count}")
                else:
                    print("[数据加载器检查] 数据集对象无 lb_files 属性，可能使用默认YOLO解析仅读 .txt。")
            except Exception as _e:
                print(f"[数据加载器检查] 无法检查 lb_files: {_e}")
        else:
            print("错误: 无法从 trainer.train_loader.dataset 获取 im_files 列表。请检查回调时机或 Ultralytics 版本。")
            print(f"trainer hasattr('train_loader'): {hasattr(trainer, 'train_loader')}")
            if hasattr(trainer, 'train_loader'):
                 print(f"trainer.train_loader hasattr('dataset'): {hasattr(trainer.train_loader, 'dataset')}")
                 if hasattr(trainer.train_loader, 'dataset'):
                      print(f"trainer.train_loader.dataset hasattr('im_files'): {hasattr(trainer.train_loader.dataset, 'im_files')}")

        if all_train_image_paths:
            if not all_train_image_paths:
                print("警告: 获取的图像路径列表为空。")
                print("--- 预加载边界框信息结束 (失败) ---")
                return

            # 确定设备
            device = trainer.device if hasattr(trainer, 'device') else \
                     (torch.device("cuda:0" if torch.cuda.is_available() else "cpu"))
            print(f"预加载使用的设备: {device}")
            # 调用 global_state 中的预加载方法
            global_state.load_all_bboxes(label_dir, all_train_image_paths, device=device)
        else:
            print("警告: 没有获取到图像路径列表，跳过预加载。")

    except Exception as e:
        print(f"在 preload_bboxes_after_setup 回调中发生错误: {e}")
        traceback.print_exc() # 打印详细的回溯信息
    print("--- 回调: on_pretrain_routine_end - 预加载边界框信息结束 ---")

def set_current_image_id_on_batch_start(trainer):
    """在每个训练批次开始时调用 - 设置当前图像ID和批次bboxes"""
    try:
        # 尝试从不同的属性获取batch信息
        batch = None
        batch_idx = None
        
        # 方法1：直接从trainer.batch获取
        if hasattr(trainer, 'batch'):
            if isinstance(trainer.batch, dict):
                batch = trainer.batch
                batch_idx = batch.get('batch_idx')
            elif isinstance(trainer.batch, (tuple, list)) and len(trainer.batch) > 0:
                batch = trainer.batch[0]  # 假设第一个元素包含图像信息
                
        # 方法2：从trainer.current_batch获取
        if batch is None and hasattr(trainer, 'current_batch'):
            if isinstance(trainer.current_batch, dict):
                batch = trainer.current_batch
                batch_idx = batch.get('batch_idx')
                
        # 检查数据加载器是否可用
        im_files_ready = hasattr(trainer, 'train_loader') and \
                        hasattr(trainer.train_loader, 'dataset') and \
                        hasattr(trainer.train_loader.dataset, 'im_files')
        
        if batch is not None and im_files_ready:
            im_files = trainer.train_loader.dataset.im_files
            batch_bboxes_raw = batch.get('bboxes') if isinstance(batch, dict) else None
            
            if batch_idx is not None and len(batch_idx) > 0 and batch_bboxes_raw is not None:
                processed_batch_bboxes = []
                batch_im_files = []  # 新增：存储批次中的所有图像ID
                
                for idx in batch_idx:
                    idx_val = idx.item() if isinstance(idx, torch.Tensor) else idx
                    if 0 <= idx_val < len(im_files):
                        img_path = im_files[idx_val]
                        image_id = Path(img_path).stem
                        batch_im_files.append(image_id)  # 新增：添加图像ID到列表
                        preloaded_bboxes = global_state.get_bboxes_for_image(image_id)
                        # 规范化：转换为张量并夹紧到[0,1]，过滤非法框
                        if preloaded_bboxes is not None:
                            try:
                                if not isinstance(preloaded_bboxes, torch.Tensor):
                                    preloaded_bboxes = torch.tensor(preloaded_bboxes, dtype=torch.float32, device=trainer.device)
                                else:
                                    preloaded_bboxes = preloaded_bboxes.to(device=trainer.device, dtype=torch.float32)
                                if preloaded_bboxes.ndim != 2 or preloaded_bboxes.shape[1] != 4:
                                    raise ValueError("bboxes shape must be [N,4]")
                                # 夹紧到[0,1]
                                preloaded_bboxes = preloaded_bboxes.clamp(0.0, 1.0)
                                # 过滤宽高或坐标无效的框
                                cx, cy, w, h = preloaded_bboxes.unbind(dim=1)
                                valid = (w > 1e-6) & (h > 1e-6) & (cx >= 0.0) & (cx <= 1.0) & (cy >= 0.0) & (cy <= 1.0)
                                preloaded_bboxes = preloaded_bboxes[valid]
                                processed_batch_bboxes.append(preloaded_bboxes)
                            except Exception:
                                processed_batch_bboxes.append(torch.zeros((0, 4), device=trainer.device))
                        else:
                            processed_batch_bboxes.append(torch.zeros((0, 4), device=trainer.device))
                
                if processed_batch_bboxes:
                    global_state.store_feature('current_batch_norm_bboxes', processed_batch_bboxes)
                    global_state.store_feature('current_batch_im_files', batch_im_files)  # 新增：存储批次图像ID列表
                    # 存储第一个图像ID
                    first_img_idx = batch_idx[0].item() if isinstance(batch_idx[0], torch.Tensor) else batch_idx[0]
                    if 0 <= first_img_idx < len(im_files):
                        first_image_id = Path(im_files[first_img_idx]).stem
                        global_state.store_feature('current_image_id', first_image_id)
                    else:
                        global_state.store_feature('current_image_id', None)
                else:
                    global_state.store_feature('current_batch_norm_bboxes', None)
                    global_state.store_feature('current_batch_im_files', None)  # 新增：清除批次图像ID列表
                    global_state.store_feature('current_image_id', None)
            else:
                global_state.store_feature('current_batch_norm_bboxes', None)
                global_state.store_feature('current_batch_im_files', None)  # 新增：清除批次图像ID列表
                global_state.store_feature('current_image_id', None)
        else:
            if not hasattr(trainer, 'batch') and not hasattr(trainer, 'current_batch'):
                print("警告: trainer 没有 batch 或 current_batch 属性")
            elif not im_files_ready:
                print("警告: 训练数据加载器未就绪")
            global_state.store_feature('current_batch_norm_bboxes', None)
            global_state.store_feature('current_batch_im_files', None)  # 新增：清除批次图像ID列表
            global_state.store_feature('current_image_id', None)
            
    except Exception as e:
        print(f"在 set_current_image_id_on_batch_start 回调中发生错误: {e}")
        traceback.print_exc()
        global_state.store_feature('current_batch_norm_bboxes', None)
        global_state.store_feature('current_batch_im_files', None)  # 新增：清除批次图像ID列表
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
def set_masks_on_batch_start(trainer, batch=None):
    """训练批次开始：确保写入 current_batch_masks，优先级：pixel masks > bbox 合成。
    要求：
      - 若两者都不可用，则报错退出（不做全零兜底）。
      - 不改变掩膜内容，不插值，不归一或 clamp，不乱位；仅按 batch 顺序取每张图对应的掩膜。
    """
    try:
        b = batch or getattr(trainer, 'batch', None) or getattr(trainer, 'current_batch', None)
        if not isinstance(b, dict) or 'img' not in b:
            global_state.store_feature('current_batch_masks', None)
            global_state.store_feature('current_batch_masks_origin', None)
            # 静默跳过：当前回调触发时机 trainer 尚未就绪
            return
        imgs = b['img']  # [B,3,H,W]
        if not isinstance(imgs, torch.Tensor) or imgs.dim() != 4:
            global_state.store_feature('current_batch_masks', None)
            global_state.store_feature('current_batch_masks_origin', None)
            # 静默跳过：等待批次图像就绪
            return
        B, _, H, W = imgs.shape

        masks_list = None
        origin = None

        # 1) 优先使用 batch 自带像素级掩膜（若存在且可直接使用）
        m_in = b.get('masks', None)
        if isinstance(m_in, torch.Tensor):
            # 允许 [B, H, W] 或 [B, 1, H, W]；尺寸必须与 imgs 一致；不做插值与数值修改
            try:
                m = m_in  # 不改变 device/dtype/内容
                if m.dim() == 3:
                    if m.shape[-2:] != (H, W):
                        raise RuntimeError("[Masks][train] Pixel masks HW mismatch with imgs; no interpolation allowed.")
                    masks_list = [m[i] for i in range(B)]  # 每张图 [H,W]
                elif m.dim() == 4:
                    if m.shape[1] != 1:
                        raise RuntimeError("[Masks][train] Pixel masks must have 1 channel if 4D; no channel slicing allowed.")
                    if m.shape[-2:] != (H, W):
                        raise RuntimeError("[Masks][train] Pixel masks HW mismatch with imgs; no interpolation allowed.")
                    masks_list = [m[i] for i in range(B)]  # 每张图 [1,H,W]
                else:
                    raise RuntimeError("[Masks][train] Pixel masks must be 3D or 4D tensor.")
                origin = 'pixel'
                print("[Masks][train] Using pixel masks from batch.")
            except Exception:
                masks_list = None

        # 2) bbox 合成（当 pixel 不可用时）
        if masks_list is None:
            bboxes = b.get('bboxes', None)
            batch_idx = b.get('batch_idx', None)
            if isinstance(bboxes, torch.Tensor) and isinstance(batch_idx, torch.Tensor):
                try:
                    masks_list = []
                    # 归一化 xywh -> 像素掩膜
                    for i in range(B):
                        mask = torch.zeros(1, H, W, dtype=torch.float32, device=imgs.device)
                        sel = batch_idx == i
                        if sel.any():
                            boxes_i = bboxes[sel]
                            for bb in boxes_i:
                                cx, cy, bw, bh = bb.tolist()
                                x1 = int(max((cx - bw / 2.0) * W, 0))
                                y1 = int(max((cy - bh / 2.0) * H, 0))
                                x2 = int(min((cx + bw / 2.0) * W, W - 1))
                                y2 = int(min((cy + bh / 2.0) * H, H - 1))
                                if x2 >= x1 and y2 >= y1:
                                    mask[:, y1:y2 + 1, x1:x2 + 1] = 1.0
                        masks_list.append(mask)
                    origin = 'bbox'
                    print("[Masks][train] Using bbox-derived masks.")
                except Exception:
                    masks_list = None

        # 不允许兜底：两种掩膜均不可用时报错退出
        if masks_list is None:
            global_state.store_feature('current_batch_masks', None)
            global_state.store_feature('current_batch_masks_origin', None)
            # 静默跳过：本批次无可用掩膜
            return

        global_state.store_feature('current_batch_masks', masks_list)
        global_state.store_feature('current_batch_masks_origin', origin)
    except Exception as e:
        print(f"[Callback] set_masks_on_batch_start error: {e}")
        traceback.print_exc()
        global_state.store_feature('current_batch_masks', None)
        global_state.store_feature('current_batch_masks_origin', None)

def log_and_clear_masks_on_val_batch_start(trainer, batch=None):
    """验证/测试批次开始：打印提示并确保不使用掩膜（清空）。"""
    try:
        existing = global_state.get_feature('current_batch_masks')
        if existing is not None:
            print("[Masks][val] Found masks in global_state, will clear to avoid eval contamination.")
        else:
            print("[Masks][val] No masks will be used in evaluation.")
        global_state.store_feature('current_batch_masks', None)
        global_state.store_feature('current_batch_masks_origin', None)
    except Exception as e:
        print(f"[Callback] log_and_clear_masks_on_val_batch_start error: {e}")
        traceback.print_exc()


def on_batch_end_clear(trainer):
    """在每个批次结束后（训练/验证）清理批次相关的全局状态，避免跨批残留。"""
    global_state.store_feature('current_batch_norm_bboxes', None)
    global_state.store_feature('current_batch_masks', None)
    global_state.store_feature('current_batch_im_files', None)
    global_state.store_feature('current_image_id', None)
    try:
        global_state.clear_edge_features()
    except Exception:
        pass



# --- 主训练逻辑 ---
if __name__ == "__main__":
    model_path = "C:/Users/Administrator/Desktop/ultralytics-main/ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml"
    data_yaml = "C:/Users/Administrator/Desktop/ultralytics-main/datasets/safe.yaml"
    epochs = 200
    batch_size = 4

    # 加载模型
    model = YOLO(model_path)
    
    # 回调注册
    # 1) 预训练流程结束后预加载 bboxes
    model.add_callback('on_pretrain_routine_end', preload_bboxes_after_setup)
    # 2) 训练批次开始：设置当前图像ID与批次 bboxes
    model.add_callback('on_train_batch_start', set_current_image_id_on_batch_start)
    # 2.1) 训练批次开始：校验标签合法性，提前阻止CUDA断言
    model.add_callback('on_train_batch_start', validate_labels_on_train_batch_start)
    # 3) 训练批次开始：按需写入掩膜（已由前向阶段基于 edge_bboxes 自动生成，这里停用避免时序未就绪导致报错）
    # model.add_callback('on_train_batch_start', set_masks_on_batch_start)
    # 注意：验证阶段不再写入占位掩膜，避免评估污染
    model.add_callback('on_train_batch_end', on_batch_end_clear)
    model.add_callback('on_val_batch_end', on_batch_end_clear)
    

    # 开始训练
    # YOLO的train方法会处理trainer和dataloader的初始化
    try:
        print("开始调用 model.train()...") 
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
    except Exception as e:
        print(f"训练过程中发生错误: {e}")
        traceback.print_exc()
