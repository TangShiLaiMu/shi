# 全局状态管理

import torch
import os
from pathlib import Path
import traceback # 导入 traceback 模块
import copy

# 调试开关与日志封装（仅在需要时打印）
DEBUG_GLOBAL_STATE = False

def _gs_log(message: str):
    if DEBUG_GLOBAL_STATE:
        print(f"[GlobalState] {message}")

class GlobalState:
    """全局状态管理类，用于在不同模块间共享数据。 
       修改：移除与单图像ID和bbox缓存相关的逻辑。
    """
    
    def __init__(self):
        self._edge_features = None
        self._feature_store = {}  # 存储批次边界框等其他特征
        self._ref_count = 0  # 边缘特征引用计数
        self._bbox_map = {}  # 存储图像ID到边界框的映射
        
    def load_all_bboxes(self, label_dir, image_paths, device=None):
        """加载所有图像的边界框信息"""
        _gs_log(f"开始加载边界框信息，标签目录: {label_dir}")
        try:
            for img_path in image_paths:
                img_id = Path(img_path).stem
                label_path = Path(label_dir) / f"{img_id}.txt"
                
                if label_path.exists():
                    # 读取标签文件
                    with open(label_path, 'r') as f:
                        lines = f.readlines()
                    
                    # 解析边界框
                    bboxes = []
                    for line in lines:
                        values = line.strip().split()
                        if len(values) >= 5:  # 确保至少有类别和4个坐标值
                            try:
                                # 转换为归一化坐标 [x_center, y_center, width, height]
                                x_center = float(values[1])
                                y_center = float(values[2])
                                width = float(values[3])
                                height = float(values[4])
                                # 简单校验一下数值范围是否在 0-1 之间 (针对归一化坐标)
                                if 0. <= x_center <= 1. and 0. <= y_center <= 1. and 0. <= width <= 1. and 0. <= height <= 1.:
                                     bboxes.append([x_center, y_center, width, height])
                                else:
                                     _gs_log(f"警告: 文件 {label_path} 中存在非法的归一化边界框坐标: {values}")
                            except ValueError:
                                _gs_log(f"警告: 文件 {label_path} 中存在非数字的边界框坐标: {values}")
                            
                    if bboxes:
                        # 转换为tensor并存储
                        bbox_tensor = torch.tensor(bboxes, device=device)
                        self._bbox_map[img_id] = bbox_tensor
                        # print(f"[GlobalState] 存储图像 '{img_id}' 的边界框，数量: {len(bboxes)}")
                    # else:
                        # print(f"[GlobalState] 图像 '{img_id}' 没有边界框 或 边界框格式错误，不存储。")
                        
                # else:
                    # print(f"[GlobalState] 警告: 未找到标签文件: {label_path}")

            _gs_log(f"成功加载 {len(self._bbox_map)} 个图像的边界框信息")
            
        except Exception as e:
            _gs_log(f"加载边界框时出错: {str(e)}")
            traceback.print_exc()
    
    def get_bboxes_for_image(self, image_id):
        """获取指定图像的边界框"""
        bboxes = self._bbox_map.get(image_id)
        # if bboxes is not None:
            # print(f"[GlobalState] 获取图像 '{image_id}' 的边界框，数量: {len(bboxes)}")
        # else:
            # print(f"[GlobalState] 未找到图像 '{image_id}' 的边界框")
        return bboxes
    
    def set_edge_features(self, features):
        """设置边缘特征，并重置引用计数"""
        # print(f"[GlobalState] 设置边缘特征. Shape: {features.shape if features is not None else 'None'}")
        if features is not None: # 只在 features 有效时更新
            # 🔧 修复：直接存储（不clone），因为model3.py已经clone过了
            # 目的：让梯度从 EdgeFusion 反向传播到 GSCNN，使 GSCNN 能够学习
            # 避免重复clone造成额外开销
            self._edge_features = features  # ✅ 保留梯度，GSCNN可学习
            self._ref_count = 0
        else:
             self._edge_features = None # 清除无效特征
             self._ref_count = 0

    
    def get_edge_features(self):
        """获取边缘特征，并增加引用计数"""
        # print(f"[GlobalState] 获取边缘特征. 当前引用计数: {self._ref_count}")
        if self._edge_features is not None:
            self._ref_count += 1
            # 🔧 关键修复：返回clone副本，防止EdgeFusion中的操作修改原始tensor
            # 原因：EdgeFusion中的.to()和F.interpolate可能会破坏Tanh的梯度链
            # clone()保留梯度链，但创建独立副本
            return self._edge_features.clone()
        # else:
             # print("[GlobalState] 获取边缘特征失败，特征为 None。")
        return None
    
    def store_feature(self, name, feature):
        """存储任意命名的特征"""
        _gs_log(f"Storing feature '{name}' with type {type(feature)}")
        if isinstance(feature, torch.Tensor):
            self._feature_store[name] = feature.detach().clone()
        elif isinstance(feature, list):
            # 存储列表时，检查内部元素是否是 Tensor，如果是则detach().clone()
            processed_list = []
            for item in feature:
                 if isinstance(item, torch.Tensor):
                      processed_list.append(item.detach().clone())
                 else:
                      processed_list.append(item) # 非 Tensor 元素直接存储
            self._feature_store[name] = processed_list
        elif feature is not None:
            self._feature_store[name] = feature
        else:
            if name in self._feature_store:
                # print(f"[GlobalState] 清除特征 '{name}'.")
                del self._feature_store[name]
        _gs_log(f"Current stored features: {list(self._feature_store.keys())}")

    def get_feature(self, name):
        """获取指定名称的特征"""
        feature = self._feature_store.get(name, None)
        # print(f"[GlobalState] 获取特征 '{name}'. Found: {feature is not None}")
        return feature
    
    def clear(self):
        """清除所有存储的特征"""
        _gs_log("清除所有全局状态。")
        self._edge_features = None
        self._feature_store.clear()
        self._bbox_map.clear()
        self._ref_count = 0 # 重置引用计数

    def clear_edge_features(self):
        """手动清除边缘特征"""
        # print("[GlobalState] 手动清除边缘特征。")
        self._edge_features = None
        self._ref_count = 0
    
    def release_reference(self):
        """释放一个引用,当引用计数为0时自动清除特征"""
        if self._ref_count > 0:
            self._ref_count -= 1
            # print(f"[GlobalState] 释放引用. 新引用计数: {self._ref_count}")
            if self._ref_count == 0 and self._edge_features is not None:
                # print("[GlobalState] 引用计数归零，自动清除边缘特征。")
                self._edge_features = None
                return True
        # else:
            # print("[GlobalState] 无法释放引用，引用计数已为零或负数。")
        return False

# 创建全局单例
global_state = GlobalState() 