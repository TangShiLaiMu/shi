#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)


"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)




"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)


"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)




"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)


"""
训练脚本：YOLOv8-EdgeAware（双检测头版本）

修复内容：
1. ✅ dataset.py: np.concatenate维度错误（reshape为[n,1]）
2. ✅ fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]
3. ✅ tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量
4. ✅ loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失
5. ✅ loss.py: 禁用调试输出

双检测头架构：
- 标准检测分支: Detect头（Layer 24）
- FT推理分支: FTInfer头（Layer 35，从Layer 14分叉）

预期效果：
- box_loss > 0（有回归损失）
- dfl_loss > 0（有分布损失）
- cls_loss逐渐下降

注意：目前只计算Detect头损失，FTInfer损失后续实现（参考yolov5-ft-polyiou_simple）
"""

from ultralytics import YOLO

print("=" * 80)
print("🚀 训练：YOLOv8-EdgeAware (双检测头版本)")
print("=" * 80)
print()
print("✅ 已完成的修复:")
print("  1. dataset.py: np.concatenate维度错误（reshape为[n,1]）")
print("  2. fourier_fitting.py: 返回x[-1]而非fourier_outputs[-1]")
print("  3. tasks.py _predict_once: 训练时合并Detect和FTInfer输出为6个张量")
print("  4. loss.py v8DetectionLoss: 过滤掉FTInfer输出，只计算Detect头损失")
print("  5. loss.py: 禁用调试输出")
print()
print("📊 双检测头架构:")
print("  - Detect头（Layer 24）：标准YOLO检测")
print("  - FTInfer头（Layer 35）：从Layer 14分叉的FT推理")
print()
print("📊 预期效果:")
print("  - box_loss > 0（有回归损失）")
print("  - dfl_loss > 0（有分布损失）")
print("  - cls_loss逐渐下降")
print()
print("⚠️  注意：目前只计算Detect头损失，FTInfer损失后续实现")
print("=" * 80)

# 创建模型
model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')

# 开始训练
results = model.train(
    data='datasets/safe.yaml',
    epochs=30,
    batch=4,
    imgsz=640,
    device=0,
    workers=0,
    patience=20,
    name='train_dual_head',
)

print("\n" + "=" * 80)
print("✅ 训练完成！")
print("=" * 80)



