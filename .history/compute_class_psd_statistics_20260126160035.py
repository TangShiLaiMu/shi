"""
统计数据集中每个类别的功率谱密度（PSD）分布

用途：
1. 分析不同类别的频谱特征
2. 为频谱一致性Loss提供参考分布
3. 验证"规整物体低频主导，复杂物体高频主导"的假设
"""

import os
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

# 配置（自动检测路径）
# 尝试多个可能的路径
POSSIBLE_PATHS = [
    "/root/autodl-tmp/calibration_dataset/train",  # 绝对路径
    "../calibration_dataset/train",  # 上级目录
    "calibration_dataset/train",  # 当前目录
    "../../calibration_dataset/train",  # 上上级目录
]

DATA_PATH = None
for path in POSSIBLE_PATHS:
    labels_path = Path(path) / "labels"
    if labels_path.exists() and labels_path.is_dir():
        DATA_PATH = path
        break

if DATA_PATH is None:
    print("⚠️  自动检测失败，使用默认路径")
    DATA_PATH = "calibration_dataset/train"

FT_COEF = 4  # Fourier系数阶数
NUM_CLASSES = 5  # 类别数
CLASS_NAMES = ['class0', 'class1', 'class2', 'class3', 'class4']  # 根据实际情况修改


def compute_psd(ft_coeffs):
    """
    计算功率谱密度
    
    Args:
        ft_coeffs: [N, cols] 或 [cols]
    
    Returns:
        psd: [N, ft_coef] 或 [ft_coef]
    """
    if len(ft_coeffs.shape) == 1:
        ft_coeffs = ft_coeffs.unsqueeze(0)
    
    N, total_cols = ft_coeffs.shape
    
    # 🔧 自动检测格式
    # 格式1: [a0, c0, a1, b1, c1, d1, ...] → 2 + 4*ft_coef
    # 格式2: [class, a0, c0, a1, b1, c1, d1, ...] → 1 + 2 + 4*ft_coef
    # 格式3: 其他变体
    
    # 尝试推断ft_coef
    if (total_cols - 2) % 4 == 0:
        # 格式1: 2 + 4*ft_coef
        ft_coef_inferred = (total_cols - 2) // 4
        start_idx = 2
        print(f"   🔍 检测到格式1: 2 + 4*{ft_coef_inferred} = {total_cols}列")
    elif (total_cols - 3) % 4 == 0:
        # 格式2: class(1) + 2 + 4*ft_coef
        ft_coef_inferred = (total_cols - 3) // 4
        start_idx = 3
        print(f"   🔍 检测到格式2: 1 + 2 + 4*{ft_coef_inferred} = {total_cols}列")
    else:
        # 尝试19列的特殊情况
        if total_cols == 19:
            ft_coef_inferred = 4
            start_idx = 3  # 跳过class + a0 + c0
            print(f"   🔍 检测到19列格式（可能包含class_id）")
        else:
            # 默认假设只有中心点 + 系数
            ft_coef_inferred = (total_cols - 2) // 4
            start_idx = 2
            print(f"   ⚠️  格式不标准，推断为: 2 + 4*{ft_coef_inferred} ≈ {total_cols}列")
    
    # 提取系数（跳过中心点a0, c0和可能的class_id）
    coeffs = ft_coeffs[:, start_idx:]  # [N, 4*ft_coef_inferred]
    
    # 确保能被4整除
    coef_cols = coeffs.shape[1]
    if coef_cols % 4 != 0:
        # 截断到最近的4的倍数
        coef_cols = (coef_cols // 4) * 4
        coeffs = coeffs[:, :coef_cols]
        ft_coef_inferred = coef_cols // 4
        print(f"   ⚠️  截断到{coef_cols}列，ft_coef={ft_coef_inferred}")
    
    # 重塑为 [N, ft_coef, 4]
    coeffs = coeffs.reshape(N, ft_coef_inferred, 4)  # [N, ft_coef, 4]
    
    # 计算功率: PSD[k] = sqrt(ak² + bk² + ck² + dk²)
    psd = torch.sqrt((coeffs ** 2).sum(dim=2) + 1e-8)  # [N, ft_coef_inferred]
    
    return psd


def compute_spectral_entropy(psd):
    """计算频谱熵"""
    psd_norm = psd / (psd.sum(dim=1, keepdim=True) + 1e-8)
    entropy = -(psd_norm * torch.log(psd_norm + 1e-8)).sum(dim=1)
    return entropy


def compute_frequency_ratio(psd):
    """计算低频/高频能量占比"""
    total_energy = psd.sum(dim=1, keepdim=True) + 1e-8
    
    ft_coef = psd.shape[1]  # 动态获取ft_coef
    
    # 低频：1-2阶（如果有的话）
    if ft_coef >= 2:
        low_freq_energy = psd[:, :2].sum(dim=1, keepdim=True)
        low_freq_ratio = (low_freq_energy / total_energy).squeeze(1)
    else:
        low_freq_ratio = psd.sum(dim=1) / (total_energy.squeeze(1) + 1e-8)
    
    # 高频：3阶以上
    if ft_coef > 2:
        high_freq_energy = psd[:, 2:].sum(dim=1, keepdim=True)
        high_freq_ratio = (high_freq_energy / total_energy).squeeze(1)
    else:
        high_freq_ratio = torch.zeros_like(low_freq_ratio)
    
    return low_freq_ratio, high_freq_ratio


def load_data():
    """加载数据集的.txt和.ft文件"""
    print("="*80)
    print("📦 加载数据集...")
    print("="*80)
    
    labels_dir = Path(DATA_PATH) / "labels"
    
    # 检查路径是否存在
    print(f"\n🔍 检查路径:")
    print(f"   - DATA_PATH: {DATA_PATH}")
    print(f"   - labels_dir: {labels_dir}")
    print(f"   - 绝对路径: {labels_dir.absolute()}")
    print(f"   - 路径存在: {labels_dir.exists()}")
    
    if not labels_dir.exists():
        print(f"\n❌ 错误：labels目录不存在！")
        print(f"\n请检查以下可能的问题:")
        print(f"1. 当前工作目录: {Path.cwd()}")
        print(f"2. 数据集是否在正确位置？")
        print(f"3. 尝试手动设置DATA_PATH（修改脚本第17-29行）")
        print(f"\n示例：DATA_PATH = '/root/autodl-tmp/calibration_dataset/train'")
        return {}
    
    # 按类别收集数据
    class_ft_coeffs = defaultdict(list)  # {cls_id: [ft_coeffs, ...]}
    
    # 遍历所有.txt文件
    txt_files = list(labels_dir.glob("*.txt"))
    print(f"\n✅ 找到 {len(txt_files)} 个标签文件")
    
    for txt_file in txt_files:
        # 读取.txt（格式：class x y w h）
        if txt_file.stat().st_size == 0:
            continue
        
        try:
            labels = np.loadtxt(txt_file, ndmin=2)
        except:
            continue
        
        # 读取对应的.ft文件
        ft_file = txt_file.with_suffix('.ft')
        if not ft_file.exists():
            continue
        
        try:
            ft_data = np.loadtxt(ft_file, ndmin=2)
        except:
            continue
        
        # 确保数量匹配
        if len(labels) != len(ft_data):
            continue
        
        # 按类别收集
        for i in range(len(labels)):
            cls_id = int(labels[i, 0])
            ft_coeffs = ft_data[i, :]  # [2+4*ft_coef]
            
            if cls_id < NUM_CLASSES:
                class_ft_coeffs[cls_id].append(ft_coeffs)
    
    # 转换为numpy数组
    for cls_id in class_ft_coeffs:
        class_ft_coeffs[cls_id] = np.array(class_ft_coeffs[cls_id])
        print(f"   类别 {cls_id}: {len(class_ft_coeffs[cls_id])} 个样本")
    
    return class_ft_coeffs


def analyze_class_psd(class_ft_coeffs):
    """分析每个类别的PSD特征"""
    print("\n" + "="*80)
    print("📊 分析类别PSD特征")
    print("="*80)
    
    class_stats = {}
    
    for cls_id in sorted(class_ft_coeffs.keys()):
        ft_coeffs = class_ft_coeffs[cls_id]
        
        if len(ft_coeffs) == 0:
            continue
        
        # 转换为torch tensor
        ft_tensor = torch.tensor(ft_coeffs, dtype=torch.float32)
        
        # 计算PSD
        psd = compute_psd(ft_tensor)  # [N, ft_coef]
        
        # 计算统计量
        psd_mean = psd.mean(dim=0).numpy()  # [ft_coef]
        psd_std = psd.std(dim=0).numpy()  # [ft_coef]
        
        # 计算频谱熵
        entropy = compute_spectral_entropy(psd).numpy()
        entropy_mean = entropy.mean()
        entropy_std = entropy.std()
        
        # 计算频率比
        low_freq_ratio, high_freq_ratio = compute_frequency_ratio(psd)
        low_freq_mean = low_freq_ratio.mean().item()
        low_freq_std = low_freq_ratio.std().item()
        high_freq_mean = high_freq_ratio.mean().item()
        high_freq_std = high_freq_ratio.std().item()
        
        # 保存统计量
        class_stats[cls_id] = {
            'psd_mean': psd_mean,
            'psd_std': psd_std,
            'entropy_mean': entropy_mean,
            'entropy_std': entropy_std,
            'low_freq_mean': low_freq_mean,
            'low_freq_std': low_freq_std,
            'high_freq_mean': high_freq_mean,
            'high_freq_std': high_freq_std,
            'num_samples': len(ft_coeffs),
        }
        
        # 打印结果
        print(f"\n类别 {cls_id} ({class_stats[cls_id]['num_samples']} 样本):")
        print(f"  📊 PSD均值: {psd_mean}")
        print(f"  📊 PSD标准差: {psd_std}")
        print(f"  🔹 低频占比: {low_freq_mean:.3f} ± {low_freq_std:.3f}")
        print(f"  🔸 高频占比: {high_freq_mean:.3f} ± {high_freq_std:.3f}")
        print(f"  🌀 频谱熵: {entropy_mean:.3f} ± {entropy_std:.3f}")
        
        # 判断类别特征
        if low_freq_mean > 0.75:
            print(f"  ✅ 规整物体（低频主导）")
        elif high_freq_mean > 0.35:
            print(f"  ✅ 复杂物体（高频显著）")
        else:
            print(f"  ⚠️  中等复杂度")
    
    return class_stats


def visualize_psd(class_ft_coeffs, class_stats):
    """可视化PSD分布"""
    print("\n" + "="*80)
    print("📈 生成PSD可视化...")
    print("="*80)
    
    # 动态获取ft_coef（从第一个类别的psd_mean）
    first_cls = sorted(class_stats.keys())[0]
    ft_coef_actual = len(class_stats[first_cls]['psd_mean'])
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. PSD均值对比
    ax = axes[0, 0]
    for cls_id in sorted(class_stats.keys()):
        psd_mean = class_stats[cls_id]['psd_mean']
        ax.plot(range(1, len(psd_mean)+1), psd_mean, marker='o', label=f'Class {cls_id}')
    ax.set_xlabel('Frequency Order')
    ax.set_ylabel('PSD Mean')
    ax.set_title('PSD Distribution by Class')
    ax.legend()
    ax.grid(True)
    
    # 2. 低频/高频占比对比
    ax = axes[0, 1]
    classes = sorted(class_stats.keys())
    low_freq = [class_stats[c]['low_freq_mean'] for c in classes]
    high_freq = [class_stats[c]['high_freq_mean'] for c in classes]
    x = np.arange(len(classes))
    width = 0.35
    ax.bar(x - width/2, low_freq, width, label='Low Freq (1-2)')
    ax.bar(x + width/2, high_freq, width, label='High Freq (3+)')
    ax.set_xlabel('Class')
    ax.set_ylabel('Energy Ratio')
    ax.set_title('Low/High Frequency Energy Ratio')
    ax.set_xticks(x)
    ax.set_xticklabels([f'C{c}' for c in classes])
    ax.legend()
    ax.grid(True, axis='y')
    
    # 3. 频谱熵对比
    ax = axes[1, 0]
    entropy_means = [class_stats[c]['entropy_mean'] for c in classes]
    entropy_stds = [class_stats[c]['entropy_std'] for c in classes]
    ax.bar(x, entropy_means, yerr=entropy_stds, capsize=5)
    ax.set_xlabel('Class')
    ax.set_ylabel('Spectral Entropy')
    ax.set_title('Spectral Entropy by Class')
    ax.set_xticks(x)
    ax.set_xticklabels([f'C{c}' for c in classes])
    ax.grid(True, axis='y')
    
    # 4. PSD标准差（类内变异性）
    ax = axes[1, 1]
    for cls_id in sorted(class_stats.keys()):
        psd_std = class_stats[cls_id]['psd_std']
        ax.plot(range(1, len(psd_std)+1), psd_std, marker='s', label=f'Class {cls_id}')
    ax.set_xlabel('Frequency Order')
    ax.set_ylabel('PSD Std')
    ax.set_title('PSD Variability by Class')
    ax.legend()
    ax.grid(True)
    
    plt.tight_layout()
    plt.savefig('class_psd_analysis.png', dpi=150)
    print("✅ 可视化保存到: class_psd_analysis.png")


def save_statistics(class_stats):
    """保存统计量为.pth文件，供训练时使用"""
    print("\n" + "="*80)
    print("💾 保存统计量...")
    print("="*80)
    
    # 动态获取ft_coef维度（从第一个类别）
    if len(class_stats) == 0:
        print("❌ 没有统计量可保存！")
        return
    
    first_cls = sorted(class_stats.keys())[0]
    ft_coef_actual = len(class_stats[first_cls]['psd_mean'])
    
    print(f"   - 检测到ft_coef = {ft_coef_actual}")
    
    # 准备保存格式
    class_psd_mean = torch.zeros(NUM_CLASSES, ft_coef_actual)
    class_psd_std = torch.ones(NUM_CLASSES, ft_coef_actual)
    class_entropy_mean = torch.zeros(NUM_CLASSES)
    class_low_freq_mean = torch.zeros(NUM_CLASSES)
    class_high_freq_mean = torch.zeros(NUM_CLASSES)
    
    for cls_id in class_stats:
        class_psd_mean[cls_id] = torch.tensor(class_stats[cls_id]['psd_mean'])
        class_psd_std[cls_id] = torch.tensor(class_stats[cls_id]['psd_std'])
        class_entropy_mean[cls_id] = float(class_stats[cls_id]['entropy_mean'])
        class_low_freq_mean[cls_id] = float(class_stats[cls_id]['low_freq_mean'])
        class_high_freq_mean[cls_id] = float(class_stats[cls_id]['high_freq_mean'])
    
    # 保存
    save_dict = {
        'class_psd_mean': class_psd_mean,
        'class_psd_std': class_psd_std,
        'class_entropy_mean': class_entropy_mean,
        'class_low_freq_mean': class_low_freq_mean,
        'class_high_freq_mean': class_high_freq_mean,
        'ft_coef': ft_coef_actual,  # 使用实际检测的值
        'num_classes': NUM_CLASSES,
    }
    
    torch.save(save_dict, 'class_psd_statistics.pth')
    print("✅ 统计量保存到: class_psd_statistics.pth")
    
    # 打印PyTorch代码（可直接复制到训练脚本）
    print("\n📋 可复制到训练脚本的代码:")
    print("-" * 80)
    print("# 加载类别PSD统计量")
    print("psd_stats = torch.load('class_psd_statistics.pth')")
    print("class_psd_mean = psd_stats['class_psd_mean']  # [nc, ft_coef]")
    print("class_psd_std = psd_stats['class_psd_std']")
    print("-" * 80)


def main():
    global DATA_PATH
    
    print("\n" + "="*80)
    print("🌟 Fourier功率谱密度（PSD）统计分析")
    print("="*80)
    print(f"数据集: {DATA_PATH}")
    print(f"Fourier系数阶数: {FT_COEF}")
    print(f"类别数: {NUM_CLASSES}")
    
    # 检查路径是否有效
    labels_dir = Path(DATA_PATH) / "labels"
    if not labels_dir.exists():
        print("\n⚠️  自动检测的路径无效！")
        print(f"\n当前工作目录: {Path.cwd()}")
        print(f"\n请输入正确的数据集路径（到train目录）:")
        print(f"示例: /root/autodl-tmp/calibration_dataset/train")
        print(f"或直接回车使用默认路径")
        
        user_path = input("\n数据集路径: ").strip()
        if user_path:
            DATA_PATH = user_path
            print(f"✅ 使用路径: {DATA_PATH}")
    
    # 1. 加载数据
    class_ft_coeffs = load_data()
    
    if len(class_ft_coeffs) == 0:
        print("❌ 未找到有效数据！")
        return
    
    # 2. 分析PSD
    class_stats = analyze_class_psd(class_ft_coeffs)
    
    # 3. 可视化
    try:
        visualize_psd(class_ft_coeffs, class_stats)
    except Exception as e:
        print(f"⚠️  可视化失败: {e}")
    
    # 4. 保存统计量
    save_statistics(class_stats)
    
    print("\n" + "="*80)
    print("✅ 分析完成！")
    print("="*80)
    print("\n下一步:")
    print("1. 查看 class_psd_analysis.png 验证类别频谱特征")
    print("2. 检查 class_psd_statistics.pth 是否生成")
    print("3. 将统计量集成到训练Loss中")
    print("   → 参考 FOURIER_PSD_ANALYSIS.md 中的实现")


if __name__ == '__main__':
    main()

