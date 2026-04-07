#!/usr/bin/env python3
"""
快速更新 tasks.py：处理推理模式下的 tuple 返回
"""

print("🔧 更新 tasks.py 处理推理模式...")

file_path = 'ultralytics/nn/tasks.py'

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 旧代码
old_code = """            # 🔧 收集检测头输出（Detect或FTInfer）
            if m.__class__.__name__ in ('Detect', 'FTInfer'):
                if isinstance(x, list):
                    detection_outputs.extend(x)  # x是3个尺度的列表
                else:
                    detection_outputs.append(x)"""

# 新代码
new_code = """            # 🔧 收集检测头输出（Detect或FTInfer）
            if m.__class__.__name__ in ('Detect', 'FTInfer'):
                # 处理不同模式的返回格式
                if isinstance(x, tuple):
                    # 推理模式：(y, x) 或 (z, x)，取第二个元素（原始输出）
                    x_outputs = x[1] if len(x) > 1 else x[0]
                    if isinstance(x_outputs, list):
                        detection_outputs.extend(x_outputs)
                    else:
                        detection_outputs.append(x_outputs)
                elif isinstance(x, list):
                    # 训练模式：直接是list
                    detection_outputs.extend(x)
                else:
                    detection_outputs.append(x)"""

if old_code in content:
    content = content.replace(old_code, new_code)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ 已更新：处理推理模式的 tuple 返回")
    print(f"   文件: {file_path}")
    print(f"   修复行: 1054-1068")
else:
    print("ℹ️  未找到需要更新的代码（可能已经更新）")

# 验证语法
print("\n🔍 验证 Python 语法...")
try:
    compile(content, file_path, 'exec')
    print("✅ 语法检查通过！")
except SyntaxError as e:
    print(f"❌ 语法错误: {e}")
    exit(1)

print("\n✅ 更新完成！")
print("\n📝 说明:")
print("  - 训练模式: Detect.forward 返回 list [P3, P4, P5]")
print("  - 推理模式: Detect.forward 返回 tuple (y, [P3, P4, P5])")
print("  - 现在两种模式都能正确收集输出")



