#!/usr/bin/env python3
"""
检查傅里叶功能是否真的启用
"""

import re

def check_training_log(log_file='nohup.out'):
    """检查训练日志中的傅里叶相关信息"""
    
    print("=" * 60)
    print("检查傅里叶功能是否启用")
    print("=" * 60)
    
    checks = {
        'cm_init': False,
        'fourier_features': False,
        'unified_matching': False,
        'fourier_loss_computed': False,
        'gradient_stop': False
    }
    
    try:
        with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            
            # 检查1: cm权重是否初始化
            if 'cm权重已初始化' in content or 'cm_buffer' in content:
                checks['cm_init'] = True
                print("✅ cm权重已初始化")
                # 提取cm值
                cm_match = re.search(r'cm权重已初始化:\s*\[([\d\.,\s]+)\]', content)
                if cm_match:
                    print(f"   值: [{cm_match.group(1)}]")
            else:
                print("❌ 未找到cm权重初始化")
            
            # 检查2: 是否检测到FTInfer特征
            if 'FTInfer特征数' in content:
                checks['fourier_features'] = True
                ft_match = re.search(r'FTInfer特征数:\s*(\d+)', content)
                if ft_match:
                    ft_num = int(ft_match.group(1))
                    if ft_num == 3:
                        print(f"✅ FTInfer特征数: {ft_num} (正确！)")
                    else:
                        print(f"⚠️  FTInfer特征数: {ft_num} (应该是3)")
                else:
                    print("✅ 检测到FTInfer特征")
            else:
                print("❌ 未检测到FTInfer特征（可能是单头模型）")
            
            # 检查3: 统一匹配是否启用
            if '统一匹配模式' in content or 'TAL匹配同步' in content:
                checks['unified_matching'] = True
                print("✅ 统一匹配模式已启用")
            else:
                print("❌ 未找到统一匹配信息")
            
            # 检查4: 梯度停止是否启用
            if '梯度停止已启用' in content:
                checks['gradient_stop'] = True
                print("✅ 梯度停止已启用")
            elif '梯度停止已禁用' in content:
                checks['gradient_stop'] = False
                print("⚠️  梯度停止已禁用")
            
            # 检查5: Fourier损失是否被计算
            if '匹配样本数' in content or 'fourier_xy_loss' in content or 'fourier_coef_loss' in content:
                checks['fourier_loss_computed'] = True
                print("✅ Fourier损失正在计算")
                
                # 提取匹配样本数
                sample_matches = re.findall(r'匹配样本数:\s*(\d+)', content)
                if sample_matches:
                    samples = [int(m) for m in sample_matches]
                    avg_samples = sum(samples) / len(samples)
                    print(f"   平均匹配样本数: {avg_samples:.1f}")
                    if avg_samples == 0:
                        print("   ⚠️  警告：匹配样本数为0，Fourier损失无效！")
            else:
                print("❌ 未找到Fourier损失计算信息")
            
            print("\n" + "=" * 60)
            print("总结")
            print("=" * 60)
            
            enabled_count = sum(checks.values())
            total_count = len(checks)
            
            if enabled_count == total_count:
                print(f"✅ 所有检查通过 ({enabled_count}/{total_count})")
                print("   傅里叶功能已完全启用！")
            elif enabled_count >= 3:
                print(f"⚠️  部分检查通过 ({enabled_count}/{total_count})")
                print("   傅里叶功能可能部分启用")
                print("\n未通过的检查:")
                for name, status in checks.items():
                    if not status:
                        print(f"   - {name}")
            else:
                print(f"❌ 大部分检查失败 ({enabled_count}/{total_count})")
                print("   傅里叶功能可能未启用！")
                print("\n建议:")
                print("   1. 检查是否使用了双头模型配置（如yolov8-Fourier-SharedNeck.yaml）")
                print("   2. 检查训练日志中的错误信息")
                print("   3. 验证batch中是否包含'fourier_targets'")
            
    except FileNotFoundError:
        print(f"❌ 未找到日志文件: {log_file}")
        print("   请指定正确的日志文件路径")

if __name__ == '__main__':
    import sys
    
    log_file = sys.argv[1] if len(sys.argv) > 1 else 'nohup.out'
    
    print(f"\n检查日志文件: {log_file}\n")
    check_training_log(log_file)
    print()






