# Ultralytics YOLO 🚀, AGPL-3.0 license

import contextlib
import json
from collections import defaultdict
from itertools import repeat
from multiprocessing.pool import ThreadPool
from pathlib import Path

import cv2
import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import ConcatDataset

from ultralytics.utils import LOCAL_RANK, NUM_THREADS, TQDM, colorstr
from ultralytics.utils.ops import resample_segments
from ultralytics.utils.torch_utils import TORCHVISION_0_18

from .augment import (
    Compose,
    Format,
    Instances,
    LetterBox,
    RandomLoadText,
    classify_augmentations,
    classify_transforms,
    v8_transforms,
)
from .base import BaseDataset
from .utils import (
    HELP_URL,
    LOGGER,
    get_hash,
    img2label_paths,
    load_dataset_cache_file,
    save_dataset_cache_file,
    verify_image,
    verify_image_label,
)

# 调试开关与日志封装（仅在需要时打印）
DEBUG_COLLATE_FN = False

def _cf_log(message: str):
    if DEBUG_COLLATE_FN:
        print(f"DEBUG (collate_fn): {message}")

# Ultralytics dataset *.cache version, >= 1.0.0 for YOLOv8
DATASET_CACHE_VERSION = "1.0.3"


class YOLODataset(BaseDataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """Initializes the YOLODataset with optional configurations for segments and keypoints."""
        self.use_segments = task == "segment"
        self.use_keypoints = task == "pose"
        self.use_obb = task == "obb"
        self.data = data
        # 支持傅里叶系数（FT）
        self.ft_coef = data.get('ft_coef', 0) if data else 0
        self.ft_length = 2 + 4 * self.ft_coef if self.ft_coef > 0 else 0
        assert not (self.use_segments and self.use_keypoints), "Can not use both segments and keypoints."
        super().__init__(*args, **kwargs)

    def cache_labels(self, path=Path("./labels.cache")):
        """
        Cache dataset labels, check images and read shapes.

        Args:
            path (Path): Path where to save the cache file. Default is Path('./labels.cache').

        Returns:
            (dict): labels.
        """
        x = {"labels": []}
        nm, nf, ne, nc, msgs = 0, 0, 0, 0, []  # number missing, found, empty, corrupt, messages
        desc = f"{self.prefix}Scanning {path.parent / path.stem}..."
        total = len(self.im_files)
        nkpt, ndim = self.data.get("kpt_shape", (0, 0))
        if self.use_keypoints and (nkpt <= 0 or ndim not in {2, 3}):
            raise ValueError(
                "'kpt_shape' in data.yaml missing or incorrect. Should be a list with [number of "
                "keypoints, number of dims (2 for x,y or 3 for x,y,visible)], i.e. 'kpt_shape: [17, 3]'"
            )
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(
                func=verify_image_label,
                iterable=zip(
                    self.im_files,
                    self.label_files,
                    repeat(self.prefix),
                    repeat(self.use_keypoints),
                    repeat(len(self.data["names"])),
                    repeat(nkpt),
                    repeat(ndim),
                ),
            )
            pbar = TQDM(results, desc=desc, total=total)
            for im_file, lb, shape, segments, keypoint, nm_f, nf_f, ne_f, nc_f, msg in pbar:
                nm += nm_f
                nf += nf_f
                ne += ne_f
                nc += nc_f
                if im_file:
                    x["labels"].append(
                        {
                            "im_file": im_file,
                            "shape": shape,
                            "cls": lb[:, 0:1],  # n, 1
                            "bboxes": lb[:, 1:],  # n, 4
                            "segments": segments,
                            "keypoints": keypoint,
                            "normalized": True,
                            "bbox_format": "xywh",
                        }
                    )
                if msg:
                    msgs.append(msg)
                pbar.desc = f"{desc} {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            pbar.close()

        if msgs:
            LOGGER.info("\n".join(msgs))
        if nf == 0:
            LOGGER.warning(f"{self.prefix}WARNING ⚠️ No labels found in {path}. {HELP_URL}")
        x["hash"] = get_hash(self.label_files + self.im_files)
        x["results"] = nf, nm, ne, nc, len(self.im_files)
        x["msgs"] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return x

    def get_labels(self):
        """Returns dictionary of labels for YOLO training."""
        self.label_files = img2label_paths(self.im_files)
        cache_path = Path(self.label_files[0]).parent.with_suffix(".cache")
        try:
            cache, exists = load_dataset_cache_file(cache_path), True  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash(self.label_files + self.im_files)  # identical hash
        except (FileNotFoundError, AssertionError, AttributeError):
            cache, exists = self.cache_labels(cache_path), False  # run cache ops

        # Display cache
        nf, nm, ne, nc, n = cache.pop("results")  # found, missing, empty, corrupt, total
        if exists and LOCAL_RANK in {-1, 0}:
            d = f"Scanning {cache_path}... {nf} images, {nm + ne} backgrounds, {nc} corrupt"
            TQDM(None, desc=self.prefix + d, total=n, initial=n)  # display results
            if cache["msgs"]:
                LOGGER.info("\n".join(cache["msgs"]))  # display warnings

        # Read cache
        [cache.pop(k) for k in ("hash", "version", "msgs")]  # remove items
        labels = cache["labels"]
        if not labels:
            LOGGER.warning(f"WARNING ⚠️ No images found in {cache_path}, training may not work correctly. {HELP_URL}")
        self.im_files = [lb["im_file"] for lb in labels]  # update im_files

        # Check if the dataset is all boxes or all segments
        lengths = ((len(lb["cls"]), len(lb["bboxes"]), len(lb["segments"])) for lb in labels)
        len_cls, len_boxes, len_segments = (sum(x) for x in zip(*lengths))
        if len_segments and len_boxes != len_segments:
            LOGGER.warning(
                f"WARNING ⚠️ Box and segment counts should be equal, but got len(segments) = {len_segments}, "
                f"len(boxes) = {len_boxes}. To resolve this only boxes will be used and all segments will be removed. "
                "To avoid this please supply either a detect or segment dataset, not a detect-segment mixed dataset."
            )
            for lb in labels:
                lb["segments"] = []
        if len_cls == 0:
            LOGGER.warning(f"WARNING ⚠️ No labels found in {cache_path}, training may not work correctly. {HELP_URL}")
        
        # 加载傅里叶系数（FT）
        if self.ft_coef > 0:
            from ultralytics.data.ft_utils import load_ft_coeffs
            import numpy as np
            
            if LOCAL_RANK in {-1, 0}:
                LOGGER.info(f"{self.prefix}Loading Fourier coefficients (ft_coef={self.ft_coef})...")
            
            for i, lb in enumerate(labels):
                # 获取对应的.ft文件路径
                ft_file = str(Path(self.label_files[i]).with_suffix('.ft'))
                
                # 准备bbox标签用于自动生成FT系数
                n_objs = len(lb["cls"])
                if n_objs > 0:
                    # 构造[n, 5]的标签数组 (class, x, y, w, h)
                    l = np.concatenate([lb["cls"], lb["bboxes"]], axis=1)
                    
                    # 加载或生成FT系数
                    ft_coeffs = load_ft_coeffs(self.label_files[i], ft_file, l, self.ft_coef)
                    lb["ft_coeffs"] = ft_coeffs  # [n, 2 + 4*ft_coef]
                else:
                    # 没有目标的图像
                    lb["ft_coeffs"] = np.zeros((0, self.ft_length), dtype=np.float32)
            
            if LOCAL_RANK in {-1, 0}:
                LOGGER.info(f"{self.prefix}Fourier coefficients loaded successfully!")
        
        return labels

    def build_transforms(self, hyp=None):
        """Builds and appends transforms to the list."""
        if self.augment:
            hyp.mosaic = hyp.mosaic if self.augment and not self.rect else 0.0
            hyp.mixup = hyp.mixup if self.augment and not self.rect else 0.0
            transforms = v8_transforms(self, self.imgsz, hyp)
        else:
            transforms = Compose([LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)])
        transforms.append(
            Format(
                bbox_format="xywh",
                normalize=True,
                return_mask=self.use_segments,
                return_keypoint=self.use_keypoints,
                return_obb=self.use_obb,
                batch_idx=True,
                mask_ratio=hyp.mask_ratio,
                mask_overlap=hyp.overlap_mask,
                bgr=hyp.bgr if self.augment else 0.0,  # only affect training.
            )
        )
        return transforms

    def close_mosaic(self, hyp):
        """Sets mosaic, copy_paste and mixup options to 0.0 and builds transformations."""
        hyp.mosaic = 0.0  # set mosaic ratio=0.0
        hyp.copy_paste = 0.0  # keep the same behavior as previous v8 close-mosaic
        hyp.mixup = 0.0  # keep the same behavior as previous v8 close-mosaic
        self.transforms = self.build_transforms(hyp)

    def update_labels_info(self, label):
        """
        Custom your label format here.

        Note:
            cls is not with bboxes now, classification and semantic segmentation need an independent cls label
            Can also support classification and semantic segmentation by adding or removing dict keys there.
        """
        bboxes = label.pop("bboxes")
        segments = label.pop("segments", [])
        keypoints = label.pop("keypoints", None)
        bbox_format = label.pop("bbox_format")
        normalized = label.pop("normalized")

        # NOTE: do NOT resample oriented boxes
        segment_resamples = 100 if self.use_obb else 1000
        if len(segments) > 0:
            # list[np.array(1000, 2)] * num_samples
            # (N, 1000, 2)
            segments = np.stack(resample_segments(segments, n=segment_resamples), axis=0)
        else:
            segments = np.zeros((0, segment_resamples, 2), dtype=np.float32)
        label["instances"] = Instances(bboxes, segments, keypoints, bbox_format=bbox_format, normalized=normalized)
        return label

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches.
           处理批次数据，包括边缘信息的传递。
        """
        # 提取原始 bboxes 和 im_files
        original_norm_bboxes_list = []
        original_im_files_list = []
        for sample in batch:
            # 处理 bbox
            if "original_norm_bboxes" in sample:
                bbox_tensor = sample["original_norm_bboxes"]
                if isinstance(bbox_tensor, torch.Tensor):
                    original_norm_bboxes_list.append(bbox_tensor)
                else:
                    original_norm_bboxes_list.append(torch.zeros((0,4)))
            else:
                original_norm_bboxes_list.append(torch.zeros((0,4)))
                
            # 处理 im_file
            if "im_file" in sample and isinstance(sample["im_file"], str):
                try:
                    im_stem = Path(sample["im_file"]).stem 
                    original_im_files_list.append(im_stem)
                except Exception:
                    original_im_files_list.append(None)
            else:
                original_im_files_list.append(None)

        # --- 调试打印（受控） ---
        _cf_log(
            f"original_norm_bboxes_list to be stored (first element type and shape if exists): "
            f"{type(original_norm_bboxes_list[0]) if original_norm_bboxes_list else 'Empty list'}, "
            f"{original_norm_bboxes_list[0].shape if original_norm_bboxes_list and isinstance(original_norm_bboxes_list[0], torch.Tensor) else 'N/A'}"
        )
        _cf_log(f"Length of original_norm_bboxes_list: {len(original_norm_bboxes_list)}")
        _cf_log(f"original_im_files_list to be stored: {original_im_files_list}")
        # --- 调试打印结束 ---

        # 构建像素级掩膜（如果可用），并存储到 global_state
        try:
            from ultralytics.nn.modules.network.global_state import global_state
            _cf_log("Attempting to store features in global_state.")

            # 生成像素级掩膜（若 batch 中包含 'masks' 或可由 'bboxes' 合成）
            current_batch_size = len(batch)
            masks_list = []
            try:
                # 优先直接使用 batch 中的像素掩膜
                if all((isinstance(b.get('masks', None), torch.Tensor) or b.get('masks', None) is None) for b in batch):
                    for b in batch:
                        m = b.get('masks', None)
                        masks_list.append(m if m is None else m.detach().cpu())
                # 如果没有像素掩膜，则退化为由 bbox 合成粗掩膜（后续在模块内还会再次兜底）
                if not any(isinstance(m, torch.Tensor) for m in masks_list):
                    for i, b in enumerate(batch):
                        bboxes = original_norm_bboxes_list[i] if i < len(original_norm_bboxes_list) else None
                        img = b.get('img', None)
                        if isinstance(img, torch.Tensor):
                            _, H, W = img.shape
                        else:
                            H = W = None
                        if isinstance(bboxes, torch.Tensor) and H is not None and W is not None and bboxes.numel() > 0:
                            mask = torch.zeros((1, H, W), dtype=torch.float32)
                            for bb in bboxes:
                                cx, cy, bw, bh = bb.tolist()
                                x1 = int(max((cx - bw / 2.0) * W, 0))
                                y1 = int(max((cy - bh / 2.0) * H, 0))
                                x2 = int(min((cx + bw / 2.0) * W, W - 1))
                                y2 = int(min((cy + bh / 2.0) * H, H - 1))
                                if x2 >= x1 and y2 >= y1:
                                    mask[:, y1:y2 + 1, x1:x2 + 1] = 1.0
                            masks_list.append(mask)
                        else:
                            masks_list.append(None)
            except Exception as e:
                _cf_log(f"Error while building masks_list: {e}")
                masks_list = [None] * current_batch_size

            # 仅当存在至少一个有效张量掩膜时才写入列表，否则写入 None，避免将全 None 列表误判为存在掩膜
            try:
                has_any_mask_tensor = any(isinstance(m, torch.Tensor) for m in masks_list)
            except Exception:
                has_any_mask_tensor = False
            global_state.store_feature('current_batch_masks', masks_list if has_any_mask_tensor else None)
            global_state.store_feature('current_batch_norm_bboxes', original_norm_bboxes_list)
            global_state.store_feature('current_batch_im_files', original_im_files_list)
            _cf_log("Successfully stored features in global_state.")
            
            # --- 添加立即检索验证 ---
            retrieved_bboxes_after_store = global_state.get_feature('current_batch_norm_bboxes')
            if retrieved_bboxes_after_store is not None:
                _cf_log(f"IMMEDIATELY retrieved bboxes from global_state. Length: {len(retrieved_bboxes_after_store)}")
                # _cf_log(f"IMMEDIATELY retrieved bboxes content (first element shape if exists): "
                #       f"{retrieved_bboxes_after_store[0].shape if len(retrieved_bboxes_after_store) > 0 and isinstance(retrieved_bboxes_after_store[0], torch.Tensor) else 'N/A or not a list of tensors'}")
            else:
                _cf_log("IMMEDIATELY retrieved bboxes from global_state IS NONE.")
            # --- 结束立即检索验证 ---

        except Exception as e:
            # --- 异常打印（受控） ---
            _cf_log("\n!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!")
            _cf_log(f"CRITICAL ERROR in collate_fn's try-block (likely during global_state.store_feature): {e}")
            import traceback
            traceback.print_exc()
            _cf_log("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!\n")
            # --- 结束增强异常打印 ---
            if 'global_state' in locals() or 'global_state' in globals(): # 这个检查理论上在导入成功后总是为真
                global_state.store_feature('current_batch_masks', None)
                global_state.store_feature('current_batch_norm_bboxes', None)
                global_state.store_feature('current_batch_im_files', None)

        # 处理原始批次数据
        new_batch = defaultdict(list)
        for sample in batch:
            for k, v in sample.items():
                if k != "original_norm_bboxes": 
                    new_batch[k].append(v)

        # 处理收集到的列表
        processed_batch = {}
        for k, v in new_batch.items():
            try: 
                if k == "img":
                    processed_batch[k] = torch.stack(v, 0)
                elif k in {"masks", "keypoints", "bboxes", "cls", "segments", "obb"}:
                    processed_batch[k] = torch.cat(v, 0)
                elif k == "ft_coeffs":  # 🔧 处理傅里叶系数
                    # ft_coeffs 是列表，每个元素是 [n_objs, ft_length] 的numpy数组或tensor
                    ft_list = []
                    ft_batch_idx_list = []  # 记录每个目标属于哪个batch
                    for batch_idx, ft_item in enumerate(v):
                        if isinstance(ft_item, np.ndarray):
                            ft_tensor = torch.from_numpy(ft_item).float()
                        elif isinstance(ft_item, torch.Tensor):
                            ft_tensor = ft_item.float()
                        else:
                            # 如果缺失，添加空tensor
                            ft_tensor = torch.zeros((0, v[0].shape[1] if len(v) > 0 and hasattr(v[0], 'shape') else 18))
                        
                        ft_list.append(ft_tensor)
                        # 为每个目标添加batch_idx
                        if ft_tensor.shape[0] > 0:
                            ft_batch_idx_list.append(torch.full((ft_tensor.shape[0], 1), batch_idx, dtype=torch.long))
                    
                    if len(ft_list) > 0 and all(isinstance(ft, torch.Tensor) for ft in ft_list):
                        processed_batch['fourier_targets'] = torch.cat(ft_list, 0)  # [total_objs, ft_length]
                        if len(ft_batch_idx_list) > 0:
                            processed_batch['ft_batch_idx'] = torch.cat(ft_batch_idx_list, 0).squeeze()  # [total_objs]
                        else:
                            processed_batch['ft_batch_idx'] = torch.zeros((0,), dtype=torch.long)
                    else:
                        processed_batch['fourier_targets'] = torch.zeros((0, 18))  # 默认ft_coef=4 -> 2+4*4=18
                        processed_batch['ft_batch_idx'] = torch.zeros((0,), dtype=torch.long)
                elif k == "batch_idx": 
                    tensor_v = []
                    for idx_val in v:
                        if isinstance(idx_val, torch.Tensor):
                            tensor_v.append(idx_val)
                        else:
                            tensor_v.append(torch.tensor([idx_val]))
                    for i in range(len(tensor_v)):
                        tensor_v[i] = tensor_v[i] + i  
                    processed_batch[k] = torch.cat(tensor_v, 0)
                else:
                    processed_batch[k] = v 
            except Exception as e:
                print(f"错误 (collate_fn): 处理键 '{k}' 时出错: {e}")
                processed_batch[k] = v

        # 添加 edge_bboxes 到 processed_batch 中，供模型前向传播使用
        processed_batch['edge_bboxes'] = original_norm_bboxes_list

        # 可选调试：检查 edge_bboxes 形状与取值范围
        try:
            if os.environ.get('EDGE_DEBUG', '0') != '0':
                B_dbg = len(original_norm_bboxes_list)
                print(f"[collate_fn][EDGE_DEBUG] batch_size={B_dbg}")
                if B_dbg > 0 and isinstance(original_norm_bboxes_list[0], torch.Tensor):
                    s0 = original_norm_bboxes_list[0].shape
                    print(f"[collate_fn][EDGE_DEBUG] edge_bboxes[0].shape={s0}")
                    if original_norm_bboxes_list[0].numel() > 0:
                        mn = float(original_norm_bboxes_list[0].min().item())
                        mx = float(original_norm_bboxes_list[0].max().item())
                        print(f"[collate_fn][EDGE_DEBUG] edge_bboxes[0] value range: [{mn:.4f}, {mx:.4f}]")
        except Exception:
            pass

        return processed_batch

    def __getitem__(self, index):
        """Returns transformed label information for given index."""
        # --- 移除调试打印 ---
        # is_training = self.augment # 近似判断是否为训练集 (训练集 augment=True)
        # if not is_training: # 只在验证时打印
        #      print(f"--- 调试 (getitem, val_mode, index={index}) ---")
        # -------------------
        
        label = self.labels[index].copy()
        label["img"], label["ori_shape"], label["resized_shape"] = self.load_image(index)
        
        # --- 移除调试打印 ---
        # if not is_training:
        #      print(f"Keys after load_image: {label.keys()}")
        #      # 检查 'instances' 对象是否存在
        #      print(f"Type of 'instances' after load_image: {type(label.get('instances'))}")
        # -------------------

        # 1. 存储原始归一化 BBoxes (在它们被放入 Instances 对象之前)
        original_bboxes_data = label["bboxes"]
        if isinstance(original_bboxes_data, np.ndarray):
            original_norm_bboxes = torch.from_numpy(original_bboxes_data).float()
        elif isinstance(original_bboxes_data, torch.Tensor):
            original_norm_bboxes = original_bboxes_data.clone().float()
        else: 
             # print(f"警告 (getitem): 未知原始 bbox 格式: {type(original_bboxes_data)}") # 保持注释掉
             original_norm_bboxes = torch.zeros((0, 4), dtype=torch.float32)

        # 2. 调用 update_labels_info 创建 Instances 对象 *之前* 进行数据增强
        #    这会修改 label 字典，添加 label['instances']
        label = self.update_labels_info(label) 
        
        # --- 移除调试打印 ---
        # if not is_training:
        #      print(f"Keys after update_labels_info: {label.keys()}")
        #      # 检查 'instances' 对象是否存在
        #      print(f"Type of 'instances' after update_labels_info: {type(label.get('instances'))}") # <-- 检查 Instances 对象
        # -------------------
        
        # 3. 应用数据增强 (Mosaic 等变换现在可以访问 label['instances'])
        # --- 移除调试打印 ---
        # if not is_training:
        #      print(f"Keys BEFORE self.transforms: {label.keys()}")
        #      # 检查 'instances' 对象是否存在
        #      print(f"Type of 'instances' BEFORE self.transforms: {type(label.get('instances'))}") # <-- 检查 Instances 对象
        # -------------------
        if self.transforms:
            label = self.transforms(label)
            # --- 移除调试打印 --- 
            # if not is_training:
            #      print(f"Keys AFTER self.transforms: {label.keys()}") # <-- 关键检查点！
            #      print(f"Type of 'instances' AFTER self.transforms: {type(label.get('instances'))}") # <-- 检查 Instances 对象
            # -------------------
        
        # 🔧 强制对齐ft_coeffs与cls的数量（修复Mosaic截断问题）
        if "ft_coeffs" in label and label["ft_coeffs"] is not None and "cls" in label:
            n_cls = len(label["cls"])
            n_ft = len(label["ft_coeffs"])
            
            if n_ft != n_cls:
                ft_dim = label["ft_coeffs"].shape[1] if len(label["ft_coeffs"].shape) > 1 else 18
                
                if n_ft < n_cls:
                    # ft_coeffs少于cls，补零
                    import numpy as np
                    padding = np.zeros((n_cls - n_ft, ft_dim), dtype=np.float32)
                    label["ft_coeffs"] = np.concatenate([label["ft_coeffs"], padding], 0)
                else:
                    # ft_coeffs多于cls，截断
                    label["ft_coeffs"] = label["ft_coeffs"][:n_cls]

        # 4. 将之前存储的原始 BBoxes 添加到最终的 label 字典中，供 collate_fn 使用
        label["original_norm_bboxes"] = original_norm_bboxes 

        # 5. 移除 Instances 对象 (如果 collate_fn 不需要它)
        label.pop("instances", None)  
        # --- 移除调试打印 ---
        # if not is_training:
        #      print(f"Keys before return: {label.keys()}")
        #      print(f"Type of 'instances' before return: {type(label.get('instances'))}") # <-- 检查 Instances 对象
        #      print(f"--- 结束调试 (getitem, val_mode, index={index}) ---")
        # -------------------
        return label


class YOLOMultiModalDataset(YOLODataset):
    """
    Dataset class for loading object detection and/or segmentation labels in YOLO format.

    Args:
        data (dict, optional): A dataset YAML dictionary. Defaults to None.
        task (str): An explicit arg to point current task, Defaults to 'detect'.

    Returns:
        (torch.utils.data.Dataset): A PyTorch dataset object that can be used for training an object detection model.
    """

    def __init__(self, *args, data=None, task="detect", **kwargs):
        """Initializes a dataset object for object detection tasks with optional specifications."""
        super().__init__(*args, data=data, task=task, **kwargs)

    def update_labels_info(self, label):
        """Add texts information for multi-modal model training."""
        labels = super().update_labels_info(label)
        # NOTE: some categories are concatenated with its synonyms by `/`.
        labels["texts"] = [v.split("/") for _, v in self.data["names"].items()]
        return labels

    def build_transforms(self, hyp=None):
        """Enhances data transformations with optional text augmentation for multi-modal training."""
        transforms = super().build_transforms(hyp)
        if self.augment:
            # NOTE: hard-coded the args for now.
            transforms.insert(-1, RandomLoadText(max_samples=min(self.data["nc"], 80), padding=True))
        return transforms


class GroundingDataset(YOLODataset):
    """Handles object detection tasks by loading annotations from a specified JSON file, supporting YOLO format."""

    def __init__(self, *args, task="detect", json_file, **kwargs):
        """Initializes a GroundingDataset for object detection, loading annotations from a specified JSON file."""
        assert task == "detect", "`GroundingDataset` only support `detect` task for now!"
        self.json_file = json_file
        super().__init__(*args, task=task, data={}, **kwargs)

    def get_img_files(self, img_path):
        """The image files would be read in `get_labels` function, return empty list here."""
        return []

    def get_labels(self):
        """Loads annotations from a JSON file, filters, and normalizes bounding boxes for each image."""
        labels = []
        LOGGER.info("Loading annotation file...")
        with open(self.json_file) as f:
            annotations = json.load(f)
        images = {f'{x["id"]:d}': x for x in annotations["images"]}
        img_to_anns = defaultdict(list)
        for ann in annotations["annotations"]:
            img_to_anns[ann["image_id"]].append(ann)
        for img_id, anns in TQDM(img_to_anns.items(), desc=f"Reading annotations {self.json_file}"):
            img = images[f"{img_id:d}"]
            h, w, f = img["height"], img["width"], img["file_name"]
            im_file = Path(self.img_path) / f
            if not im_file.exists():
                continue
            self.im_files.append(str(im_file))
            bboxes = []
            cat2id = {}
            texts = []
            for ann in anns:
                if ann["iscrowd"]:
                    continue
                box = np.array(ann["bbox"], dtype=np.float32)
                box[:2] += box[2:] / 2
                box[[0, 2]] /= float(w)
                box[[1, 3]] /= float(h)
                if box[2] <= 0 or box[3] <= 0:
                    continue

                cat_name = " ".join([img["caption"][t[0] : t[1]] for t in ann["tokens_positive"]])
                if cat_name not in cat2id:
                    cat2id[cat_name] = len(cat2id)
                    texts.append([cat_name])
                cls = cat2id[cat_name]  # class
                box = [cls] + box.tolist()
                if box not in bboxes:
                    bboxes.append(box)
            lb = np.array(bboxes, dtype=np.float32) if len(bboxes) else np.zeros((0, 5), dtype=np.float32)
            labels.append(
                {
                    "im_file": im_file,
                    "shape": (h, w),
                    "cls": lb[:, 0:1],  # n, 1
                    "bboxes": lb[:, 1:],  # n, 4
                    "normalized": True,
                    "bbox_format": "xywh",
                    "texts": texts,
                }
            )
        return labels

    def build_transforms(self, hyp=None):
        """Configures augmentations for training with optional text loading; `hyp` adjusts augmentation intensity."""
        transforms = super().build_transforms(hyp)
        if self.augment:
            # NOTE: hard-coded the args for now.
            transforms.insert(-1, RandomLoadText(max_samples=80, padding=True))
        return transforms


class YOLOConcatDataset(ConcatDataset):
    """
    Dataset as a concatenation of multiple datasets.

    This class is useful to assemble different existing datasets.
    """

    @staticmethod
    def collate_fn(batch):
        """Collates data samples into batches."""
        return YOLODataset.collate_fn(batch)


# TODO: support semantic segmentation
class SemanticDataset(BaseDataset):
    """
    Semantic Segmentation Dataset.

    This class is responsible for handling datasets used for semantic segmentation tasks. It inherits functionalities
    from the BaseDataset class.

    Note:
        This class is currently a placeholder and needs to be populated with methods and attributes for supporting
        semantic segmentation tasks.
    """

    def __init__(self):
        """Initialize a SemanticDataset object."""
        super().__init__()


class ClassificationDataset:
    """
    Extends torchvision ImageFolder to support YOLO classification tasks, offering functionalities like image
    augmentation, caching, and verification. It's designed to efficiently handle large datasets for training deep
    learning models, with optional image transformations and caching mechanisms to speed up training.

    This class allows for augmentations using both torchvision and Albumentations libraries, and supports caching images
    in RAM or on disk to reduce IO overhead during training. Additionally, it implements a robust verification process
    to ensure data integrity and consistency.

    Attributes:
        cache_ram (bool): Indicates if caching in RAM is enabled.
        cache_disk (bool): Indicates if caching on disk is enabled.
        samples (list): A list of tuples, each containing the path to an image, its class index, path to its .npy cache
                        file (if caching on disk), and optionally the loaded image array (if caching in RAM).
        torch_transforms (callable): PyTorch transforms to be applied to the images.
    """

    def __init__(self, root, args, augment=False, prefix=""):
        """
        Initialize YOLO object with root, image size, augmentations, and cache settings.

        Args:
            root (str): Path to the dataset directory where images are stored in a class-specific folder structure.
            args (Namespace): Configuration containing dataset-related settings such as image size, augmentation
                parameters, and cache settings. It includes attributes like `imgsz` (image size), `fraction` (fraction
                of data to use), `scale`, `fliplr`, `flipud`, `cache` (disk or RAM caching for faster training),
                `auto_augment`, `hsv_h`, `hsv_s`, `hsv_v`, and `crop_fraction`.
            augment (bool, optional): Whether to apply augmentations to the dataset. Default is False.
            prefix (str, optional): Prefix for logging and cache filenames, aiding in dataset identification and
                debugging. Default is an empty string.
        """
        import torchvision  # scope for faster 'import ultralytics'

        # Base class assigned as attribute rather than used as base class to allow for scoping slow torchvision import
        if TORCHVISION_0_18:  # 'allow_empty' argument first introduced in torchvision 0.18
            self.base = torchvision.datasets.ImageFolder(root=root, allow_empty=True)
        else:
            self.base = torchvision.datasets.ImageFolder(root=root)
        self.samples = self.base.samples
        self.root = self.base.root

        # Initialize attributes
        if augment and args.fraction < 1.0:  # reduce training fraction
            self.samples = self.samples[: round(len(self.samples) * args.fraction)]
        self.prefix = colorstr(f"{prefix}: ") if prefix else ""
        self.cache_ram = args.cache is True or str(args.cache).lower() == "ram"  # cache images into RAM
        if self.cache_ram:
            LOGGER.warning(
                "WARNING ⚠️ Classification `cache_ram` training has known memory leak in "
                "https://github.com/ultralytics/ultralytics/issues/9824, setting `cache_ram=False`."
            )
            self.cache_ram = False
        self.cache_disk = str(args.cache).lower() == "disk"  # cache images on hard drive as uncompressed *.npy files
        self.samples = self.verify_images()  # filter out bad images
        self.samples = [list(x) + [Path(x[0]).with_suffix(".npy"), None] for x in self.samples]  # file, index, npy, im
        scale = (1.0 - args.scale, 1.0)  # (0.08, 1.0)
        self.torch_transforms = (
            classify_augmentations(
                size=args.imgsz,
                scale=scale,
                hflip=args.fliplr,
                vflip=args.flipud,
                erasing=args.erasing,
                auto_augment=args.auto_augment,
                hsv_h=args.hsv_h,
                hsv_s=args.hsv_s,
                hsv_v=args.hsv_v,
            )
            if augment
            else classify_transforms(size=args.imgsz, crop_fraction=args.crop_fraction)
        )

    def __getitem__(self, i):
        """Returns subset of data and targets corresponding to given indices."""
        f, j, fn, im = self.samples[i]  # filename, index, filename.with_suffix('.npy'), image
        if self.cache_ram:
            if im is None:  # Warning: two separate if statements required here, do not combine this with previous line
                im = self.samples[i][3] = cv2.imread(f)
        elif self.cache_disk:
            if not fn.exists():  # load npy
                np.save(fn.as_posix(), cv2.imread(f), allow_pickle=False)
            im = np.load(fn)
        else:  # read image
            im = cv2.imread(f)  # BGR
        # Convert NumPy array to PIL image
        im = Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        sample = self.torch_transforms(im)
        return {"img": sample, "cls": j}

    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.samples)

    def verify_images(self):
        """Verify all images in dataset."""
        desc = f"{self.prefix}Scanning {self.root}..."
        path = Path(self.root).with_suffix(".cache")  # *.cache file path

        with contextlib.suppress(FileNotFoundError, AssertionError, AttributeError):
            cache = load_dataset_cache_file(path)  # attempt to load a *.cache file
            assert cache["version"] == DATASET_CACHE_VERSION  # matches current version
            assert cache["hash"] == get_hash([x[0] for x in self.samples])  # identical hash
            nf, nc, n, samples = cache.pop("results")  # found, missing, empty, corrupt, total
            if LOCAL_RANK in {-1, 0}:
                d = f"{desc} {nf} images, {nc} corrupt"
                TQDM(None, desc=d, total=n, initial=n)
                if cache["msgs"]:
                    LOGGER.info("\n".join(cache["msgs"]))  # display warnings
            return samples

        # Run scan if *.cache retrieval failed
        nf, nc, msgs, samples, x = 0, 0, [], [], {}
        with ThreadPool(NUM_THREADS) as pool:
            results = pool.imap(func=verify_image, iterable=zip(self.samples, repeat(self.prefix)))
            pbar = TQDM(results, desc=desc, total=len(self.samples))
            for sample, nf_f, nc_f, msg in pbar:
                if nf_f:
                    samples.append(sample)
                if msg:
                    msgs.append(msg)
                nf += nf_f
                nc += nc_f
                pbar.desc = f"{desc} {nf} images, {nc} corrupt"
            pbar.close()
        if msgs:
            LOGGER.info("\n".join(msgs))
        x["hash"] = get_hash([x[0] for x in self.samples])
        x["results"] = nf, nc, len(samples), samples
        x["msgs"] = msgs  # warnings
        save_dataset_cache_file(self.prefix, path, x, DATASET_CACHE_VERSION)
        return samples
