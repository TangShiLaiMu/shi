#!/usr/bin/env python3
"""
替换官方loss.py和tal.py后，修复tasks.py中的双检测头处理
"""

import re
from pathlib import Path

print("=" * 80)
print("🔧 修复tasks.py中的双检测头处理")
print("=" * 80)

tasks_file = Path('ultralytics/nn/tasks.py')

if not tasks_file.exists():
    print(f"❌ 文件不存在: {tasks_file}")
    exit(1)

# 读取文件
with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 查找DetectionModel.loss方法
# 需要在 self.criterion(preds, batch) 之前添加过滤逻辑

old_pattern = r'''(def loss\(self, batch, preds=None\):
        """
        Compute loss\.

        Args:
            batch \(dict\): Batch to compute loss on
            preds \(torch\.Tensor \| List\[torch\.Tensor\]\): Predictions\.
        """
        if getattr\(self, "criterion", None\) is None:
            self\.criterion = self\.init_criterion\(\)

        # 从 batch 中提取 edge_bboxes 并传递给 forward
        #preds = self\.forward\(batch\["img"\]\) if preds is None else preds
        edge_bboxes = batch\.get\('edge_bboxes', None\)
        preds = self\.forward\(batch\["img"\], edge_bboxes=edge_bboxes\) if preds is None else preds
        
        # .+ 双检测头处理.+
        # .+
        # .+
        return self\.criterion\(preds, batch\))'''

new_code = '''def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        # 从 batch 中提取 edge_bboxes 并传递给 forward
        edge_bboxes = batch.get('edge_bboxes', None)
        preds = self.forward(batch["img"], edge_bboxes=edge_bboxes) if preds is None else preds
        
        # ✅ 双检测头处理：过滤FTInfer输出
        # 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个
        # 官方loss.py不支持双检测头，所以需要在这里过滤
        if isinstance(preds, list) and len(preds) == 6:
            preds = preds[:3]  # 只取Detect头的P3, P4, P5
        
        return self.criterion(preds, batch)'''

# 尝试替换
if re.search(old_pattern, content, re.DOTALL):
    content = re.sub(old_pattern, new_code, content, flags=re.DOTALL)
    print("✅ 找到并更新了DetectionModel.loss方法")
else:
    print("⚠️  使用简单匹配方法...")
    # 简单方法：查找特定行并替换
    lines = content.split('\n')
    new_lines = []
    i = 0
    found = False
    
    while i < len(lines):
        line = lines[i]
        
        # 查找特征行
        if 'return self.criterion(preds, batch)' in line and not found:
            # 向上检查是否是DetectionModel.loss
            context_start = max(0, i - 20)
            context = '\n'.join(lines[context_start:i])
            
            if 'edge_bboxes = batch.get' in context and 'def loss(self, batch, preds=None):' in context:
                found = True
                # 在return之前插入过滤逻辑
                new_lines.append('')
                new_lines.append('        # ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append('        # 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
                new_lines.append('        if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append('            preds = preds[:3]  # 只取Detect头的P3, P4, P5')
                new_lines.append('')
                print("✅ 插入了双检测头过滤逻辑")
        
        new_lines.append(line)
        i += 1
    
    if found:
        content = '\n'.join(new_lines)
    else:
        print("❌ 未找到合适的插入位置")
        exit(1)

# 写回文件
with open(tasks_file, 'w', encoding='utf-8') as f:
    f.write(content)

print("\n" + "=" * 80)
print("📋 完成")
print("=" * 80)
print("\n✅ tasks.py已更新")
print("✅ 现在可以使用官方loss.py和tal.py，同时保持EdgeAware双检测头支持")
print("\n下一步:")
print("  1. 删除cache: rm /root/autodl-tmp/calibration_dataset/*/labels.cache")
print("  2. 测试训练: python train_yolov8n_pure.py")
print("=" * 80)


"""
替换官方loss.py和tal.py后，修复tasks.py中的双检测头处理
"""

import re
from pathlib import Path

print("=" * 80)
print("🔧 修复tasks.py中的双检测头处理")
print("=" * 80)

tasks_file = Path('ultralytics/nn/tasks.py')

if not tasks_file.exists():
    print(f"❌ 文件不存在: {tasks_file}")
    exit(1)

# 读取文件
with open(tasks_file, 'r', encoding='utf-8') as f:
    content = f.read()

# 查找DetectionModel.loss方法
# 需要在 self.criterion(preds, batch) 之前添加过滤逻辑

old_pattern = r'''(def loss\(self, batch, preds=None\):
        """
        Compute loss\.

        Args:
            batch \(dict\): Batch to compute loss on
            preds \(torch\.Tensor \| List\[torch\.Tensor\]\): Predictions\.
        """
        if getattr\(self, "criterion", None\) is None:
            self\.criterion = self\.init_criterion\(\)

        # 从 batch 中提取 edge_bboxes 并传递给 forward
        #preds = self\.forward\(batch\["img"\]\) if preds is None else preds
        edge_bboxes = batch\.get\('edge_bboxes', None\)
        preds = self\.forward\(batch\["img"\], edge_bboxes=edge_bboxes\) if preds is None else preds
        
        # .+ 双检测头处理.+
        # .+
        # .+
        return self\.criterion\(preds, batch\))'''

new_code = '''def loss(self, batch, preds=None):
        """
        Compute loss.

        Args:
            batch (dict): Batch to compute loss on
            preds (torch.Tensor | List[torch.Tensor]): Predictions.
        """
        if getattr(self, "criterion", None) is None:
            self.criterion = self.init_criterion()

        # 从 batch 中提取 edge_bboxes 并传递给 forward
        edge_bboxes = batch.get('edge_bboxes', None)
        preds = self.forward(batch["img"], edge_bboxes=edge_bboxes) if preds is None else preds
        
        # ✅ 双检测头处理：过滤FTInfer输出
        # 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个
        # 官方loss.py不支持双检测头，所以需要在这里过滤
        if isinstance(preds, list) and len(preds) == 6:
            preds = preds[:3]  # 只取Detect头的P3, P4, P5
        
        return self.criterion(preds, batch)'''

# 尝试替换
if re.search(old_pattern, content, re.DOTALL):
    content = re.sub(old_pattern, new_code, content, flags=re.DOTALL)
    print("✅ 找到并更新了DetectionModel.loss方法")
else:
    print("⚠️  使用简单匹配方法...")
    # 简单方法：查找特定行并替换
    lines = content.split('\n')
    new_lines = []
    i = 0
    found = False
    
    while i < len(lines):
        line = lines[i]
        
        # 查找特征行
        if 'return self.criterion(preds, batch)' in line and not found:
            # 向上检查是否是DetectionModel.loss
            context_start = max(0, i - 20)
            context = '\n'.join(lines[context_start:i])
            
            if 'edge_bboxes = batch.get' in context and 'def loss(self, batch, preds=None):' in context:
                found = True
                # 在return之前插入过滤逻辑
                new_lines.append('')
                new_lines.append('        # ✅ 双检测头处理：过滤FTInfer输出')
                new_lines.append('        # 如果有6个张量（Detect 3个 + FTInfer 3个），只取Detect头的前3个')
                new_lines.append('        if isinstance(preds, list) and len(preds) == 6:')
                new_lines.append('            preds = preds[:3]  # 只取Detect头的P3, P4, P5')
                new_lines.append('')
                print("✅ 插入了双检测头过滤逻辑")
        
        new_lines.append(line)
        i += 1
    
    if found:
        content = '\n'.join(new_lines)
    else:
        print("❌ 未找到合适的插入位置")
        exit(1)

# 写回文件
with open(tasks_file, 'w', encoding='utf-8') as f:
    f.write(content)

print("\n" + "=" * 80)
print("📋 完成")
print("=" * 80)
print("\n✅ tasks.py已更新")
print("✅ 现在可以使用官方loss.py和tal.py，同时保持EdgeAware双检测头支持")
print("\n下一步:")
print("  1. 删除cache: rm /root/autodl-tmp/calibration_dataset/*/labels.cache")
print("  2. 测试训练: python train_yolov8n_pure.py")
print("=" * 80)

