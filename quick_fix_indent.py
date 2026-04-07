#!/usr/bin/env python3
"""
快速修复 tasks.py 缩进错误
"""

import re

file_path = 'ultralytics/nn/tasks.py'

print("🔧 修复 tasks.py 缩进错误...")

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 修复缩进
old_code = """                if 'Fourier' not in criterion_class_name:
                    # 标准v8DetectionLoss：只使用前3个(Detect头)
                if not hasattr(self, '_dual_head_warned'):
                    print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                    self._dual_head_warned = True
                raw_preds_for_loss = raw_preds_for_loss[:3]
                else:
                    # ImprovedFourierDetectionLoss：使用全部6个输出
                    if not hasattr(self, '_dual_head_fourier_warned'):
                        print("✅ 双检测头模型：使用全部6个输出(Detect+FTInfer)进行傅里叶损失计算")
                        self._dual_head_fourier_warned = True"""

new_code = """                if 'Fourier' not in criterion_class_name:
                    # 标准v8DetectionLoss：只使用前3个(Detect头)
                    if not hasattr(self, '_dual_head_warned'):
                        print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                        self._dual_head_warned = True
                    raw_preds_for_loss = raw_preds_for_loss[:3]
                else:
                    # ImprovedFourierDetectionLoss：使用全部6个输出
                    if not hasattr(self, '_dual_head_fourier_warned'):
                        print("✅ 双检测头模型：使用全部6个输出(Detect+FTInfer)进行傅里叶损失计算")
                        self._dual_head_fourier_warned = True"""

if old_code in content:
    content = content.replace(old_code, new_code)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ 缩进错误已修复！")
    print(f"   文件: {file_path}")
    print(f"   修复行: 804-812")
else:
    print("ℹ️  未找到需要修复的代码（可能已经修复）")

# 验证语法
print("\n🔍 验证 Python 语法...")
try:
    compile(content, file_path, 'exec')
    print("✅ 语法检查通过！")
except SyntaxError as e:
    print(f"❌ 语法错误: {e}")
    exit(1)

print("\n✅ 修复完成！现在可以运行训练脚本了。")



