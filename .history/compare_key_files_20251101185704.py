#!/usr/bin/env python3
"""
对比官方 v8.2.88 和 EdgeAware 版本的关键文件差异
"""

from pathlib import Path
import difflib
import sys

def compare_files(official_path, custom_path, file_desc):
    """对比两个文件的差异"""
    print("\n" + "=" * 100)
    print(f"📄 {file_desc}")
    print("=" * 100)
    
    if not official_path.exists():
        print(f"❌ 官方文件不存在: {official_path}")
        return
    
    if not custom_path.exists():
        print(f"❌ 自定义文件不存在: {custom_path}")
        return
    
    # 读取文件内容
    try:
        with open(official_path, 'r', encoding='utf-8') as f:
            official_lines = f.readlines()
        with open(custom_path, 'r', encoding='utf-8') as f:
            custom_lines = f.readlines()
    except Exception as e:
        print(f"❌ 读取文件失败: {e}")
        return
    
    # 基本统计
    official_size = official_path.stat().st_size
    custom_size = custom_path.stat().st_size
    official_line_count = len(official_lines)
    custom_line_count = len(custom_lines)
    
    print(f"\n📊 文件统计:")
    print(f"   官方: {official_size//1024:4d} KB, {official_line_count:5d} 行")
    print(f"   自定义: {custom_size//1024:4d} KB, {custom_line_count:5d} 行")
    print(f"   差异: {(custom_size-official_size)//1024:+4d} KB, {custom_line_count-official_line_count:+5d} 行")
    
    # 生成差异
    diff = list(difflib.unified_diff(
        official_lines, 
        custom_lines,
        fromfile=f'官方/{official_path.name}',
        tofile=f'自定义/{custom_path.name}',
        lineterm='',
        n=2  # 上下文行数
    ))
    
    if not diff:
        print("\n✅ 文件内容完全相同")
        return
    
    # 统计修改
    additions = sum(1 for line in diff if line.startswith('+') and not line.startswith('+++'))
    deletions = sum(1 for line in diff if line.startswith('-') and not line.startswith('---'))
    
    print(f"\n📝 修改统计:")
    print(f"   新增: {additions} 行")
    print(f"   删除: {deletions} 行")
    print(f"   净增: {additions - deletions:+d} 行")
    
    # 显示关键差异区域
    print(f"\n🔍 关键差异区域 (前10个):")
    
    diff_blocks = []
    current_block = []
    in_diff = False
    
    for line in diff:
        if line.startswith('@@'):
            if current_block:
                diff_blocks.append(current_block)
            current_block = [line]
            in_diff = True
        elif in_diff:
            current_block.append(line)
            if len(current_block) > 20:  # 限制每个块的大小
                diff_blocks.append(current_block)
                current_block = []
                in_diff = False
    
    if current_block:
        diff_blocks.append(current_block)
    
    # 显示前10个差异块
    for i, block in enumerate(diff_blocks[:10], 1):
        print(f"\n   📌 差异块 {i}:")
        for line in block[:15]:  # 每个块最多显示15行
            if line.startswith('@@'):
                print(f"      {line}")
            elif line.startswith('+'):
                print(f"      ➕ {line[1:].rstrip()}")
            elif line.startswith('-'):
                print(f"      ➖ {line[1:].rstrip()}")
            else:
                print(f"         {line.rstrip()}")
        if len(block) > 15:
            print(f"      ... (省略 {len(block)-15} 行)")
    
    if len(diff_blocks) > 10:
        print(f"\n   ⚠️  还有 {len(diff_blocks)-10} 个差异块未显示")

def analyze_specific_changes(custom_path, patterns):
    """分析特定的修改模式"""
    if not custom_path.exists():
        return []
    
    findings = []
    try:
        with open(custom_path, 'r', encoding='utf-8') as f:
            content = f.read()
            for pattern, desc in patterns:
                if pattern in content:
                    findings.append(desc)
    except:
        pass
    
    return findings

# 主程序
print("=" * 100)
print("🔍 官方 v8.2.88 vs EdgeAware 版本 - 核心文件差异对比")
print("=" * 100)

# 定义路径
base_official = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics-8.2.88\ultralytics')
base_custom = Path(r'C:\Users\Administrator\Desktop\ultralytics-main\ultralytics')

# 检查目录存在性
if not base_official.exists():
    print(f"\n❌ 官方目录不存在: {base_official}")
    sys.exit(1)

if not base_custom.exists():
    print(f"\n❌ 自定义目录不存在: {base_custom}")
    sys.exit(1)

# 对比文件列表
files_to_compare = [
    ('utils/__init__.py', 'utils/__init__.py', 'utils/__init__.py - 工具初始化'),
    ('utils/loss.py', 'utils/loss.py', 'utils/loss.py - 损失函数'),
    ('utils/tal.py', 'utils/tal.py', 'utils/tal.py - TaskAlignedAssigner'),
    ('nn/modules/head.py', 'nn/modules/head.py', 'nn/modules/head.py - 检测头'),
]

# 执行对比
for official_rel, custom_rel, desc in files_to_compare:
    official_file = base_official / official_rel
    custom_file = base_custom / custom_rel
    compare_files(official_file, custom_file, desc)

# 分析特定修改
print("\n\n" + "=" * 100)
print("🔬 特定修改分析")
print("=" * 100)

print("\n📌 loss.py 中的 EdgeAware 修改:")
loss_patterns = [
    ('detect_only=False', '✅ 增加了 detect_only 参数（用于双检测头）'),
    ('if isinstance(feats, list) and len(feats) == 6:', '✅ 处理双检测头（6个输出）'),
    ('feats = feats[:3]', '✅ 过滤 FTInfer 头，只使用 Detect 头'),
    ('EdgeAwareLoss', '✅ 新增 EdgeAwareLoss 类'),
    ('bbox_iou_for_nms', '✅ 使用 WIoU/EIoU 而非标准 IoU'),
]
loss_findings = analyze_specific_changes(base_custom / 'utils/loss.py', loss_patterns)
for finding in loss_findings:
    print(f"   {finding}")

print("\n📌 tal.py 中的 EdgeAware 修改:")
tal_patterns = [
    ('gt_(-32.0)', '✅ 扩大正样本选择范围（-32像素，适应小目标）'),
    ('topk=50', '✅ 增加 topk 候选数量（原始13）'),
    ('alpha=0.2', '✅ 降低分类权重（原始1.0）'),
    ('beta=2.5', '✅ 降低 IoU 权重（原始6.0）'),
    ('EIoU=True', '✅ 使用 EIoU 而非 CIoU'),
]
tal_findings = analyze_specific_changes(base_custom / 'utils/tal.py', tal_patterns)
for finding in tal_findings:
    print(f"   {finding}")

print("\n📌 head.py 中的 EdgeAware 修改:")
head_patterns = [
    ('FTDetect', '✅ 新增 FTDetect 检测头（傅里叶系数输出）'),
    ('self.ft_coef', '✅ 傅里叶系数相关参数'),
    ('self.ft_length', '✅ 傅里叶系数输出长度'),
]
head_findings = analyze_specific_changes(base_custom / 'nn/modules/head.py', head_patterns)
for finding in head_findings:
    print(f"   {finding}")

# 总结
print("\n\n" + "=" * 100)
print("📋 差异总结")
print("=" * 100)

print("""
1️⃣  **utils/loss.py** - 关键修改：
   • 双检测头支持（6输出 → 3输出过滤）
   • WIoU/EIoU 替代标准 IoU
   • EdgeAwareLoss 类（边缘感知损失）
   • TaskAlignedAssigner 参数优化（topk=50, alpha=0.2, beta=2.5）

2️⃣  **utils/tal.py** - 关键修改：
   • 扩大正样本选择范围（gt_(-32.0)，适应小目标）
   • 优化 assigner 参数（更激进的正样本策略）
   • 使用 EIoU 而非 CIoU

3️⃣  **nn/modules/head.py** - 关键修改：
   • 新增 FTDetect 检测头（输出傅里叶系数）
   • 傅里叶系数相关参数和前向传播逻辑
   • 支持形状学习的边缘感知推理

4️⃣  **utils/__init__.py** - 预计修改：
   • 可能新增 EdgeAware 相关工具函数
   • 版本信息保持 8.2.88

⚠️  **风险分析**:
   • gt_(-32.0) 修改可能导致过多正样本，影响训练稳定性
   • 双检测头逻辑需要确保 FTInfer 损失单独计算
   • WIoU/EIoU 修改可能与官方更新不兼容

💡 **建议**:
   • 这些修改是 EdgeAware 功能的核心，必须保留
   • 如果要回退到纯净版本，需要完整替换这4个文件
   • 建议使用你的完整版本（v8.2.88 + EdgeAware）直接上传
""")

print("=" * 100)
print("✅ 对比完成")
print("=" * 100)

