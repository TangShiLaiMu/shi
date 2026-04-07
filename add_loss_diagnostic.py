#!/usr/bin/env python3
"""
在损失计算前添加诊断输出
"""

file_path = 'ultralytics/nn/tasks.py'

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 在 raw_preds_for_loss 赋值后添加诊断
old_code = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # - 标准 v8DetectionLoss: 只需要前3个(Detect头)
        # - ImprovedFourierDetectionLoss: 需要全部6个(Detect+FTInfer)
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:"""

new_code = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # - 标准 v8DetectionLoss: 只需要前3个(Detect头)
        # - ImprovedFourierDetectionLoss: 需要全部6个(Detect+FTInfer)
        
        # 🔍 诊断输出（前10个batch打印一次）
        if not hasattr(self, '_loss_diagnostic_count'):
            self._loss_diagnostic_count = 0
        
        if self._loss_diagnostic_count < 10:
            print(f"\\n🔍 [损失计算诊断] Batch {self._loss_diagnostic_count + 1}:")
            print(f"   raw_preds类型: {type(raw_preds)}")
            if isinstance(raw_preds, (list, tuple)):
                print(f"   raw_preds长度: {len(raw_preds)}")
            print(f"   raw_preds_for_loss类型: {type(raw_preds_for_loss)}")
            if isinstance(raw_preds_for_loss, list):
                print(f"   raw_preds_for_loss长度: {len(raw_preds_for_loss)}")
                for i, p in enumerate(raw_preds_for_loss[:6]):
                    if isinstance(p, torch.Tensor):
                        print(f"     [{i}]: Tensor, shape={p.shape}")
            print(f"   损失函数类型: {self.criterion.__class__.__name__}")
            self._loss_diagnostic_count += 1
        
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:"""

if old_code in content:
    content = content.replace(old_code, new_code)
    
    # 添加 torch 导入
    if 'import torch.nn as nn' in content and 'import torch' not in content.split('import torch.nn')[0]:
        content = content.replace('import torch.nn as nn', 'import torch\nimport torch.nn as nn')
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ 已添加损失计算诊断输出")
    print("   前10个batch会打印 raw_preds_for_loss 的详细信息")
else:
    print("ℹ️  未找到需要修改的代码")

print("\n🔧 现在需要：")
print("   1. 停止当前训练：pkill -f python")
print("   2. 重新安装：pip install -e .")
print("   3. 重新训练：python train_edgeaware_dual_fixed.py")
print("   4. 查看前10个batch的诊断输出")



