#!/usr/bin/env python3
"""
强制修复 tasks.py：处理推理模式的 tuple 返回
"""

import re

file_path = 'ultralytics/nn/tasks.py'

print("🔧 强制修复 tasks.py...")

with open(file_path, 'r', encoding='utf-8') as f:
    content = f.read()

# 方法1：尝试匹配已有的代码
patterns = [
    # 模式1：当前可能的代码
    (
        r"(\s+)# 🔧 收集检测头输出（Detect或FTInfer）\n"
        r"(\s+)if m\.__class__\.__name__ in \('Detect', 'FTInfer'\):\n"
        r"(\s+)if isinstance\(x, list\):\n"
        r"(\s+)detection_outputs\.extend\(x\)  # x是3个尺度的列表\n"
        r"(\s+)else:\n"
        r"(\s+)detection_outputs\.append\(x\)",
        
        r"\1# 🔧 收集检测头输出（Detect或FTInfer）\n"
        r"\2if m.__class__.__name__ in ('Detect', 'FTInfer'):\n"
        r"\2    # 处理不同模式的返回格式\n"
        r"\2    if isinstance(x, tuple):\n"
        r"\2        # 推理模式：(y, x) 或 (z, x)，取第二个元素（原始输出）\n"
        r"\2        x_outputs = x[1] if len(x) > 1 else x[0]\n"
        r"\2        if isinstance(x_outputs, list):\n"
        r"\2            detection_outputs.extend(x_outputs)\n"
        r"\2        else:\n"
        r"\2            detection_outputs.append(x_outputs)\n"
        r"\2    elif isinstance(x, list):\n"
        r"\2        # 训练模式：直接是list\n"
        r"\2        detection_outputs.extend(x)\n"
        r"\2    else:\n"
        r"\2        detection_outputs.append(x)"
    ),
    # 模式2：可能已经有 tuple 处理但不完整
    (
        r"(\s+)if m\.__class__\.__name__ in \('Detect', 'FTInfer'\):\n"
        r"(\s+)if isinstance\(x, tuple\):",
        
        None  # 如果匹配到这个，说明已经修复过了
    )
]

fixed = False
for i, pattern in enumerate(patterns):
    if pattern[1] is None:
        # 检查模式
        if re.search(pattern[0], content):
            print(f"✅ 已包含 tuple 处理逻辑（模式{i+1}匹配）")
            fixed = True
            break
    else:
        # 替换模式
        new_content = re.sub(pattern[0], pattern[1], content)
        if new_content != content:
            content = new_content
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(content)
            print(f"✅ 已修复（使用模式{i+1}）")
            fixed = True
            break

if not fixed:
    print("❌ 未找到匹配的代码模式")
    print("\n🔍 尝试查找相关代码...")
    
    # 查找可能的位置
    if "detection_outputs = []" in content:
        print("✅ 找到 detection_outputs 初始化")
        
        # 查找检测头收集代码
        match = re.search(r"if m\.__class__\.__name__ in \('Detect', 'FTInfer'\):", content)
        if match:
            pos = match.start()
            # 显示上下文
            start = max(0, pos - 200)
            end = min(len(content), pos + 300)
            print("\n📋 找到的代码片段:")
            print("-" * 80)
            print(content[start:end])
            print("-" * 80)
        else:
            print("❌ 未找到检测头收集代码")
    else:
        print("❌ 未找到 detection_outputs 初始化")

# 验证语法
try:
    compile(content, file_path, 'exec')
    print("\n✅ 语法检查通过！")
except SyntaxError as e:
    print(f"\n❌ 语法错误: {e}")
    exit(1)

print("\n📝 下一步：")
print("   1. 检查修复：python3 check_tasks_current.py")
print("   2. 重新安装：pip install -e .")
print("   3. 运行诊断：python3 diagnose_model_output.py")



