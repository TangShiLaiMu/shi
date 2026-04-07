# Ultralytics YOLO 🚀, AGPL-3.0 license
"""傅里叶检测预测器模块"""

import torch
import numpy as np
from typing import List, Tuple, Optional, Union
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.utils.fourier import (
    generate_fourier_curve_from_coeffs,
    fourier_coeffs_to_bbox,
    is_point_inside_fourier_curve
)
from ultralytics.utils import ops
from ultralytics.utils.plotting import Annotator, colors
from ultralytics.utils.torch_utils import select_device


class FourierDetectionPredictor(DetectionPredictor):
    """
    傅里叶检测预测器
    
    继承自DetectionPredictor，但输出傅里叶系数而非边界框
    """
    
    def __init__(self, model, overrides=None, _callbacks=None):
        """
        初始化傅里叶检测预测器
        
        Args:
            model: 傅里叶检测模型
            overrides: 覆盖参数
            _callbacks: 回调函数
        """
        super().__init__(model, overrides, _callbacks)
        self.ft_coef = getattr(model, 'ft_coef', 8)  # 傅里叶系数项数
        self.ft_length = 2 + 4 * self.ft_coef  # 中心点 + 傅里叶系数长度
    
    def postprocess(self, preds, img, orig_imgs):
        """
        后处理傅里叶检测结果
        
        Args:
            preds: 模型原始预测
            img: 输入图像
            orig_imgs: 原始图像
            
        Returns:
            List: 后处理后的结果列表
        """
        # 分离傅里叶系数和类别预测
        ft_preds = preds[..., :self.ft_length]
        cls_preds = preds[..., self.ft_length:]
        
        # 应用分类激活函数
        cls_preds = torch.sigmoid(cls_preds)
        
        # 后处理傅里叶系数
        results = []
        for i, (ft_pred, cls_pred) in enumerate(zip(ft_preds, cls_preds)):
            # 获取有效检测
            valid_mask = cls_pred.max(dim=-1)[0] > self.args.conf
            if not valid_mask.any():
                results.append([])
                continue
            
            # 过滤有效检测
            valid_ft = ft_pred[valid_mask]
            valid_cls = cls_pred[valid_mask]
            
            # 转换为结果格式
            result = self._convert_to_results(valid_ft, valid_cls, orig_imgs[i] if orig_imgs else None)
            results.append(result)
        
        return results
    
    def _convert_to_results(self, ft_pred: torch.Tensor, cls_pred: torch.Tensor, 
                           orig_img: Optional[np.ndarray] = None) -> List[dict]:
        """
        将傅里叶预测转换为结果格式
        
        Args:
            ft_pred: 傅里叶系数预测
            cls_pred: 类别预测
            orig_img: 原始图像
            
        Returns:
            List[dict]: 结果列表
        """
        results = []
        
        for i in range(len(ft_pred)):
            # 获取傅里叶系数
            ft_coeffs = ft_pred[i].detach().cpu().numpy()
            
            # 获取类别和置信度
            cls_scores = cls_pred[i].detach().cpu().numpy()
            cls_id = np.argmax(cls_scores)
            confidence = cls_scores[cls_id]
            
            # 生成傅里叶轮廓
            try:
                contour = self._generate_contour(ft_coeffs)
                bbox = self._contour_to_bbox(contour)
                
                result = {
                    'fourier_coeffs': ft_coeffs,
                    'contour': contour,
                    'bbox': bbox,
                    'class_id': int(cls_id),
                    'confidence': float(confidence),
                    'class_name': self.model.names[cls_id] if hasattr(self.model, 'names') else f'class_{cls_id}'
                }
                results.append(result)
                
            except Exception as e:
                # 如果生成失败，跳过这个检测
                continue
        
        return results
    
    def _generate_contour(self, ft_coeffs: np.ndarray, num_points: int = 100) -> np.ndarray:
        """
        从傅里叶系数生成轮廓
        
        Args:
            ft_coeffs: 傅里叶系数
            num_points: 轮廓点数
            
        Returns:
            np.ndarray: 轮廓点 [num_points, 2]
        """
        try:
            x_curve, y_curve = generate_fourier_curve_from_coeffs(ft_coeffs, num_points)
            contour = np.column_stack([x_curve, y_curve])
            return contour
        except:
            # 如果生成失败，返回默认轮廓
            center_x, center_y = ft_coeffs[:2]
            radius = 10
            theta = np.linspace(0, 2*np.pi, num_points)
            x = center_x + radius * np.cos(theta)
            y = center_y + radius * np.sin(theta)
            return np.column_stack([x, y])
    
    def _contour_to_bbox(self, contour: np.ndarray) -> List[float]:
        """
        从轮廓计算边界框
        
        Args:
            contour: 轮廓点
            
        Returns:
            List[float]: [x1, y1, x2, y2]
        """
        x_min, y_min = contour.min(axis=0)
        x_max, y_max = contour.max(axis=0)
        return [float(x_min), float(y_min), float(x_max), float(y_max)]
    
    def plot_predictions(self, batch, preds, paths, save_dir=None, names=None):
        """
        绘制傅里叶检测预测结果
        
        Args:
            batch: 批次数据
            preds: 预测结果
            paths: 图像路径
            save_dir: 保存目录
            names: 类别名称
        """
        # 获取图像
        imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
        
        # 绘制每张图像的结果
        for i, (img, pred, path) in enumerate(zip(imgs, preds, paths)):
            if len(pred) == 0:
                continue
            
            # 转换为numpy图像
            if isinstance(img, torch.Tensor):
                img = img.cpu().numpy().transpose(1, 2, 0)
                img = (img * 255).astype(np.uint8)
            
            # 创建注释器
            annotator = Annotator(img, line_width=3, font_size=9, example=names)
            
            # 绘制每个检测结果
            for det in pred:
                # 绘制轮廓
                contour = det['contour']
                if len(contour) > 2:
                    # 转换为整数坐标
                    contour_int = contour.astype(np.int32)
                    annotator.polygon(contour_int, color=colors(det['class_id'], True))
                
                # 绘制边界框
                bbox = det['bbox']
                annotator.box_label(bbox, f"{det['class_name']} {det['confidence']:.2f}", 
                                  color=colors(det['class_id'], True))
            
            # 保存结果
            if save_dir:
                save_path = save_dir / f"fourier_det_{i}.png"
                annotator.save(save_path)
    
    def stream_inference(self, source=None, model=None, stream=False, **kwargs):
        """
        流式推理接口
        
        Args:
            source: 输入源
            model: 模型
            stream: 是否流式
            **kwargs: 其他参数
            
        Yields:
            dict: 推理结果
        """
        # 设置模型
        if model is None:
            model = self.model
        
        # 设置设备
        device = select_device(self.args.device)
        model = model.to(device)
        
        # 流式推理
        for batch in self.stream_inference_batch(source, model, stream, **kwargs):
            # 后处理
            results = self.postprocess(batch['preds'], batch['img'], batch['orig_imgs'])
            
            # 转换为标准格式
            for i, result in enumerate(results):
                yield {
                    'path': batch['paths'][i] if 'paths' in batch else None,
                    'img': batch['orig_imgs'][i] if 'orig_imgs' in batch else None,
                    'results': result,
                    'fourier_detections': result
                }
    
    def predict_fourier_contours(self, source, conf=0.25, iou=0.45, **kwargs):
        """
        预测傅里叶轮廓
        
        Args:
            source: 输入源
            conf: 置信度阈值
            iou: IoU阈值
            **kwargs: 其他参数
            
        Returns:
            List: 傅里叶轮廓结果
        """
        # 设置参数
        self.args.conf = conf
        self.args.iou = iou
        
        # 执行推理
        results = self(source, **kwargs)
        
        # 提取傅里叶轮廓
        fourier_results = []
        for result in results:
            if hasattr(result, 'fourier_detections'):
                fourier_results.extend(result.fourier_detections)
            elif isinstance(result, list):
                fourier_results.extend(result)
        
        return fourier_results
    
    def export_fourier_data(self, results, output_path):
        """
        导出傅里叶数据
        
        Args:
            results: 推理结果
            output_path: 输出路径
        """
        import json
        
        export_data = []
        for result in results:
            if isinstance(result, dict) and 'fourier_coeffs' in result:
                export_data.append({
                    'fourier_coeffs': result['fourier_coeffs'].tolist(),
                    'class_id': result['class_id'],
                    'confidence': result['confidence'],
                    'bbox': result['bbox']
                })
        
        with open(output_path, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        print(f"傅里叶数据已导出到: {output_path}")


def create_fourier_predictor(model_path: str, **kwargs) -> FourierDetectionPredictor:
    """
    创建傅里叶检测预测器
    
    Args:
        model_path: 模型路径
        **kwargs: 其他参数
        
    Returns:
        FourierDetectionPredictor: 傅里叶检测预测器
    """
    from ultralytics import YOLO
    
    # 加载模型
    model = YOLO(model_path)
    
    # 创建预测器
    predictor = FourierDetectionPredictor(model, **kwargs)
    
    return predictor
