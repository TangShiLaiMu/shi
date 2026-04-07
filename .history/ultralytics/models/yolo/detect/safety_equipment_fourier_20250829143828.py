# Ultralytics YOLO 🚀, AGPL-3.0 license
"""安全装备傅里叶检测模块 - 结合傅里叶轮廓描述和关键点检测"""

import torch
import numpy as np
import cv2
from typing import List, Tuple, Optional, Union, Dict
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.fourier import (
    compute_fourier_coefficients,
    generate_fourier_curve_from_coeffs,
    fourier_coeffs_to_bbox,
    is_point_inside_fourier_curve
)
from ultralytics.utils import ops
from ultralytics.utils.plotting import Annotator, colors
from ultralytics.utils.torch_utils import select_device


class SafetyEquipmentFourierPredictor(DetectionPredictor):
    """
    安全装备傅里叶检测预测器
    
    结合傅里叶轮廓描述和关键点检测来识别工人的安全装备：
    - 安全帽 (safety_helmet)
    - 反光衣 (reflective_vest) 
    - 安全鞋 (safety_shoes)
    - 防护手套 (safety_gloves)
    """
    
    def __init__(self, model, overrides=None, _callbacks=None):
        """
        初始化安全装备傅里叶检测预测器
        
        Args:
            model: 傅里叶检测模型
            overrides: 覆盖参数
            _callbacks: 回调函数
        """
        super().__init__(model, overrides, _callbacks)
        self.ft_coef = getattr(model, 'ft_coef', 12)  # 傅里叶系数项数
        self.kpt_shape = getattr(model, 'kpt_shape', (8, 3))  # 关键点形状 (数量, 维度)
        self.ft_length = 2 + 4 * self.ft_coef  # 中心点 + 傅里叶系数长度
        self.kpt_length = self.kpt_shape[0] * self.kpt_shape[1]  # 关键点长度
        
        # 安全装备类别定义
        self.safety_classes = {
            0: 'safety_helmet',      # 安全帽
            1: 'reflective_vest',    # 反光衣
            2: 'safety_shoes',       # 安全鞋
            3: 'safety_gloves',      # 防护手套
            4: 'safety_glasses',     # 防护眼镜
            5: 'ear_protection',     # 听力保护
            6: 'respirator',         # 呼吸防护
            7: 'fall_protection'     # 防坠落装备
        }
        
        # 关键点定义（针对不同装备类型）
        self.equipment_keypoints = {
            'safety_helmet': {
                'points': ['top', 'left_ear', 'right_ear', 'front', 'back'],
                'description': '安全帽的关键点：顶部、左耳、右耳、前部、后部'
            },
            'reflective_vest': {
                'points': ['left_shoulder', 'right_shoulder', 'left_waist', 'right_waist', 'center_chest'],
                'description': '反光衣的关键点：左肩、右肩、左腰、右腰、胸部中心'
            },
            'safety_shoes': {
                'points': ['toe', 'heel', 'left_side', 'right_side'],
                'description': '安全鞋的关键点：脚尖、脚跟、左侧、右侧'
            }
        }
    
    def postprocess(self, preds, img, orig_imgs):
        """
        后处理安全装备傅里叶检测结果
        
        Args:
            preds: 模型原始预测
            img: 输入图像
            orig_imgs: 原始图像
            
        Returns:
            List: 后处理后的结果列表
        """
        # 分离傅里叶系数、关键点和类别预测
        ft_preds = preds[..., :self.ft_length]
        kpt_preds = preds[..., self.ft_length:self.ft_length + self.kpt_length]
        cls_preds = preds[..., self.ft_length + self.kpt_length:]
        
        # 应用分类激活函数
        cls_preds = torch.sigmoid(cls_preds)
        
        # 后处理结果
        results = []
        for i, (ft_pred, kpt_pred, cls_pred) in enumerate(zip(ft_preds, kpt_preds, cls_preds)):
            # 获取有效检测
            valid_mask = cls_pred.max(dim=-1)[0] > self.args.conf
            if not valid_mask.any():
                results.append([])
                continue
            
            # 过滤有效检测
            valid_ft = ft_pred[valid_mask]
            valid_kpt = kpt_pred[valid_mask]
            valid_cls = cls_pred[valid_mask]
            
            # 转换为结果格式
            result = self._convert_to_safety_results(
                valid_ft, valid_kpt, valid_cls, 
                orig_imgs[i] if orig_imgs else None
            )
            results.append(result)
        
        return results
    
    def _convert_to_safety_results(self, ft_pred: torch.Tensor, kpt_pred: torch.Tensor, 
                                 cls_pred: torch.Tensor, orig_img: Optional[np.ndarray] = None) -> List[dict]:
        """
        将傅里叶预测转换为安全装备检测结果格式
        
        Args:
            ft_pred: 傅里叶系数预测
            kpt_pred: 关键点预测
            cls_pred: 类别预测
            orig_img: 原始图像
            
        Returns:
            List[dict]: 安全装备检测结果列表
        """
        results = []
        
        for i in range(len(ft_pred)):
            # 获取傅里叶系数
            ft_coeffs = ft_pred[i].detach().cpu().numpy()
            
            # 获取关键点
            kpts = kpt_pred[i].detach().cpu().numpy()
            kpts = kpts.reshape(self.kpt_shape[0], self.kpt_shape[1])
            
            # 获取类别和置信度
            cls_scores = cls_pred[i].detach().cpu().numpy()
            cls_id = np.argmax(cls_scores)
            confidence = cls_scores[cls_id]
            class_name = self.safety_classes.get(cls_id, f'unknown_{cls_id}')
            
            # 生成傅里叶轮廓
            try:
                x_contour, y_contour = generate_fourier_curve_from_coeffs(ft_coeffs, 100)
                contour = np.column_stack([x_contour, y_contour])
            except Exception as e:
                print(f"生成傅里叶轮廓失败: {e}")
                contour = None
            
            # 获取边界框
            bbox = fourier_coeffs_to_bbox(ft_coeffs)
            
            # 构建结果字典
            result = {
                'class_id': cls_id,
                'class_name': class_name,
                'confidence': float(confidence),
                'fourier_coeffs': ft_coeffs.tolist(),
                'keypoints': kpts.tolist(),
                'contour': contour.tolist() if contour is not None else None,
                'bbox': bbox.tolist() if bbox is not None else None,
                'equipment_type': class_name,
                'safety_compliance': self._check_safety_compliance(class_name, kpts, ft_coeffs)
            }
            
            results.append(result)
        
        return results
    
    def _check_safety_compliance(self, class_name: str, keypoints: np.ndarray, 
                                fourier_coeffs: np.ndarray) -> Dict[str, any]:
        """
        检查安全装备的合规性
        
        Args:
            class_name: 装备类别名称
            keypoints: 关键点坐标
            fourier_coeffs: 傅里叶系数
            
        Returns:
            Dict: 合规性检查结果
        """
        compliance = {
            'is_compliant': True,
            'confidence_score': 0.0,
            'warnings': [],
            'recommendations': []
        }
        
        # 根据装备类型进行特定的合规性检查
        if class_name == 'safety_helmet':
            compliance.update(self._check_helmet_compliance(keypoints, fourier_coeffs))
        elif class_name == 'reflective_vest':
            compliance.update(self._check_vest_compliance(keypoints, fourier_coeffs))
        elif class_name == 'safety_shoes':
            compliance.update(self._check_shoes_compliance(keypoints, fourier_coeffs))
        
        return compliance
    
    def _check_helmet_compliance(self, keypoints: np.ndarray, fourier_coeffs: np.ndarray) -> Dict[str, any]:
        """检查安全帽合规性"""
        warnings = []
        recommendations = []
        
        # 检查关键点可见性
        visible_kpts = keypoints[:, 2] > 0.5
        if not visible_kpts.all():
            warnings.append("部分关键点不可见，可能影响检测准确性")
            recommendations.append("调整拍摄角度以获得更好的关键点可见性")
        
        # 检查安全帽形状（通过傅里叶系数）
        if fourier_coeffs is not None:
            # 分析傅里叶系数的对称性
            symmetry_score = self._analyze_helmet_symmetry(fourier_coeffs)
            if symmetry_score < 0.7:
                warnings.append("安全帽形状不对称，可能未正确佩戴")
                recommendations.append("请正确佩戴安全帽，确保贴合头部")
        
        return {
            'is_compliant': len(warnings) == 0,
            'confidence_score': 0.85,
            'warnings': warnings,
            'recommendations': recommendations
        }
    
    def _check_vest_compliance(self, keypoints: np.ndarray, fourier_coeffs: np.ndarray) -> Dict[str, any]:
        """检查反光衣合规性"""
        warnings = []
        recommendations = []
        
        # 检查关键点分布
        if keypoints.shape[0] >= 5:
            shoulder_width = np.linalg.norm(keypoints[0][:2] - keypoints[1][:2])
            waist_width = np.linalg.norm(keypoints[2][:2] - keypoints[3][:2])
            
            if shoulder_width < waist_width * 0.8:
                warnings.append("反光衣可能未正确穿着")
                recommendations.append("请确保反光衣完全展开并正确穿着")
        
        return {
            'is_compliant': len(warnings) == 0,
            'confidence_score': 0.80,
            'warnings': warnings,
            'recommendations': recommendations
        }
    
    def _check_shoes_compliance(self, keypoints: np.ndarray, fourier_coeffs: np.ndarray) -> Dict[str, any]:
        """检查安全鞋合规性"""
        warnings = []
        recommendations = []
        
        # 检查鞋子的方向性
        if keypoints.shape[0] >= 4:
            toe_heel_vector = keypoints[0][:2] - keypoints[1][:2]
            if np.linalg.norm(toe_heel_vector) < 50:  # 假设像素单位
                warnings.append("安全鞋检测可能不准确")
                recommendations.append("请确保鞋子完全可见")
        
        return {
            'is_compliant': len(warnings) == 0,
            'confidence_score': 0.75,
            'warnings': warnings,
            'recommendations': recommendations
        }
    
    def _analyze_helmet_symmetry(self, fourier_coeffs: np.ndarray) -> float:
        """分析安全帽的对称性"""
        try:
            # 提取x和y方向的傅里叶系数
            an = fourier_coeffs[1:5]  # 前4个x方向系数
            cn = fourier_coeffs[9:13]  # 前4个y方向系数
            
            # 计算对称性指标
            x_symmetry = np.mean(np.abs(an[::2])) / (np.mean(np.abs(an[1::2])) + 1e-6)
            y_symmetry = np.mean(np.abs(cn[::2])) / (np.mean(np.abs(cn[1::2])) + 1e-6)
            
            # 归一化对称性分数
            symmetry_score = min(1.0, (x_symmetry + y_symmetry) / 2)
            return symmetry_score
        except:
            return 0.5
    
    def predict_safety_equipment(self, source, **kwargs):
        """
        预测安全装备
        
        Args:
            source: 输入图像或视频
            **kwargs: 其他参数
            
        Returns:
            List: 安全装备检测结果
        """
        results = self.predict(source, **kwargs)
        return self._process_safety_results(results)
    
    def _process_safety_results(self, results):
        """处理安全装备检测结果"""
        processed_results = []
        
        for result in results:
            if hasattr(result, 'keypoints') and hasattr(result, 'fourier_coeffs'):
                # 已经是安全装备检测结果
                processed_results.append(result)
            else:
                # 转换标准检测结果为安全装备格式
                processed_result = self._convert_standard_to_safety(result)
                if processed_result:
                    processed_results.append(processed_result)
        
        return processed_results
    
    def _convert_standard_to_safety(self, result):
        """将标准检测结果转换为安全装备格式"""
        try:
            # 这里需要根据实际情况进行转换
            # 暂时返回None，表示无法转换
            return None
        except:
            return None
    
    def visualize_safety_detection(self, image, results, save_path=None):
        """
        可视化安全装备检测结果
        
        Args:
            image: 输入图像
            results: 检测结果
            save_path: 保存路径
            
        Returns:
            np.ndarray: 可视化后的图像
        """
        # 创建注释器
        annotator = Annotator(image)
        
        for result in results:
            if not isinstance(result, dict):
                continue
                
            # 绘制边界框
            if result.get('bbox'):
                bbox = result['bbox']
                class_name = result.get('class_name', 'unknown')
                confidence = result.get('confidence', 0.0)
                
                # 根据装备类型选择颜色
                color = self._get_equipment_color(class_name)
                
                # 绘制边界框和标签
                annotator.box_label(
                    bbox, 
                    f"{class_name} {confidence:.2f}",
                    color=color
                )
            
            # 绘制关键点
            if result.get('keypoints'):
                keypoints = np.array(result['keypoints'])
                for i, kpt in enumerate(keypoints):
                    if kpt[2] > 0.5:  # 只绘制可见的关键点
                        x, y = int(kpt[0]), int(kpt[1])
                        annotator.circle((x, y), radius=3, color=(0, 255, 0), thickness=-1)
            
            # 绘制傅里叶轮廓
            if result.get('contour'):
                contour = np.array(result['contour'])
                if len(contour) > 2:
                    contour = contour.astype(np.int32)
                    cv2.polylines(image, [contour], True, (255, 0, 0), 2)
        
        # 保存结果
        if save_path:
            cv2.imwrite(save_path, image)
        
        return image
    
    def _get_equipment_color(self, class_name: str) -> Tuple[int, int, int]:
        """根据装备类型获取颜色"""
        color_map = {
            'safety_helmet': (0, 255, 0),      # 绿色
            'reflective_vest': (255, 255, 0),  # 黄色
            'safety_shoes': (0, 255, 255),     # 青色
            'safety_gloves': (255, 0, 255),    # 洋红色
            'safety_glasses': (255, 165, 0),   # 橙色
            'ear_protection': (128, 0, 128),   # 紫色
            'respirator': (165, 42, 42),       # 棕色
            'fall_protection': (0, 0, 255)     # 红色
        }
        return color_map.get(class_name, (128, 128, 128))  # 默认灰色


def create_safety_equipment_predictor(model_path: str, **kwargs):
    """
    创建安全装备傅里叶检测预测器
    
    Args:
        model_path: 模型路径
        **kwargs: 其他参数
        
    Returns:
        SafetyEquipmentFourierPredictor: 预测器实例
    """
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO(model_path)
    
    # 创建预测器
    predictor = SafetyEquipmentFourierPredictor(model, **kwargs)
    
    return predictor
