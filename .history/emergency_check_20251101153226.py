#!/usr/bin/env python3
"""
紧急检查：验证所有关键修复是否已应用
"""
import re

def check_all_critical_fixes():
    print("="*80)
    print("🚨 紧急检查：验证关键修复")
    print("="*80)
    
    issues = []
    
    # 1. 检查 tal.py L233
    print("\n【检查1】ultralytics/utils/tal.py L233 - 正样本候选区域扩大")
    try:
        with open('ultralytics/utils/tal.py', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        line_233 = lines[232].strip()  # Line 233 (0-indexed: 232)
        print(f"  第233行: {line_233}")
        
        if 'gt_(-8.0)' in line_233 or 'gt_(-8)' in line_233:
            print(f"  ✅ 修复已应用：扩大正样本候选区域到bbox外8像素")
        elif 'gt_(eps)' in line_233:
            print(f"  ❌ 修复未应用：仍使用默认的 gt_(eps)")
            issues.append("tal.py L233 未修复")
        else:
            print(f"  ⚠️  无法确认，请手动检查")
            issues.append("tal.py L233 状态未知")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"tal.py 检查失败: {e}")
    
    # 2. 检查 loss.py 中的 TaskAlignedAssigner 参数
    print("\n【检查2】ultralytics/utils/loss.py - TaskAlignedAssigner 参数")
    try:
        with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 查找 TaskAlignedAssigner 的初始化
        pattern = r'TaskAlignedAssigner\(topk=(\d+).*?alpha=([\d.]+).*?beta=([\d.]+)\)'
        matches = re.findall(pattern, content)
        
        if matches:
            for topk, alpha, beta in matches:
                print(f"  找到配置: topk={topk}, alpha={alpha}, beta={beta}")
                if int(topk) >= 20 and float(alpha) <= 0.5 and float(beta) <= 6.0:
                    print(f"    ✅ 参数已优化")
                else:
                    print(f"    ⚠️  参数可能未优化（预期: topk>=20, alpha<=0.5, beta<=6.0）")
                    issues.append(f"TaskAlignedAssigner 参数未优化: topk={topk}, alpha={alpha}, beta={beta}")
        else:
            print(f"  ⚠️  未找到 TaskAlignedAssigner 初始化")
            issues.append("未找到 TaskAlignedAssigner 配置")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"loss.py 检查失败: {e}")
    
    # 3. 检查 dataset.py L202
    print("\n【检查3】ultralytics/data/dataset.py L202 - np.concatenate 维度")
    try:
        with open('ultralytics/data/dataset.py', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 查找包含 np.concatenate 和 lb["cls"] 的行
        found = False
        for i, line in enumerate(lines[195:210], start=196):  # 搜索 L196-L210
            if 'np.concatenate' in line and 'lb["cls"]' in line:
                print(f"  第{i}行: {line.strip()}")
                if '.reshape(-1, 1)' in line:
                    print(f"  ✅ 修复已应用：lb['cls'].reshape(-1, 1)")
                    found = True
                else:
                    print(f"  ❌ 修复未应用：缺少 .reshape(-1, 1)")
                    issues.append("dataset.py L202 未修复")
                    found = True
                break
        
        if not found:
            print(f"  ⚠️  未找到相关代码")
            issues.append("dataset.py concatenate 未找到")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"dataset.py 检查失败: {e}")
    
    # 4. 检查 YAML 配置
    print("\n【检查4】safe.yaml - 路径配置")
    try:
        with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否包含 Windows 路径
        if '\\' in content or 'C:' in content or 'D:' in content:
            print(f"  ❌ 包含 Windows 路径！")
            issues.append("safe.yaml 包含 Windows 路径")
        else:
            print(f"  ✅ 路径格式正确（无 Windows 路径）")
        
        # 检查 nc
        nc_match = re.search(r'nc:\s*(\d+)', content)
        if nc_match:
            nc = int(nc_match.group(1))
            print(f"  nc = {nc}")
            if nc == 8:
                print(f"    ✅ nc 正确")
            else:
                print(f"    ⚠️  nc={nc}，预期为8")
                issues.append(f"nc 不正确: {nc}")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"safe.yaml 检查失败: {e}")
    
    # 5. 总结
    print("\n" + "="*80)
    print("📊 检查结果")
    print("="*80)
    
    if not issues:
        print("✅ 所有关键修复已正确应用！")
        print("\n但训练仍然失败（Instances=0），可能原因：")
        print("  1. bbox 尺寸过小（<8×8像素），需要更激进的修复（gt_(-16.0)）")
        print("  2. 数据增强过度缩小目标")
        print("  3. 标签数据本身有问题")
    else:
        print(f"❌ 发现 {len(issues)} 个问题：")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\n请先修复上述问题，再重新训练！")
    
    print("="*80)
    return len(issues) == 0

if __name__ == '__main__':
    import sys
    success = check_all_critical_fixes()
    sys.exit(0 if success else 1)


"""
紧急检查：验证所有关键修复是否已应用
"""
import re

def check_all_critical_fixes():
    print("="*80)
    print("🚨 紧急检查：验证关键修复")
    print("="*80)
    
    issues = []
    
    # 1. 检查 tal.py L233
    print("\n【检查1】ultralytics/utils/tal.py L233 - 正样本候选区域扩大")
    try:
        with open('ultralytics/utils/tal.py', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        line_233 = lines[232].strip()  # Line 233 (0-indexed: 232)
        print(f"  第233行: {line_233}")
        
        if 'gt_(-8.0)' in line_233 or 'gt_(-8)' in line_233:
            print(f"  ✅ 修复已应用：扩大正样本候选区域到bbox外8像素")
        elif 'gt_(eps)' in line_233:
            print(f"  ❌ 修复未应用：仍使用默认的 gt_(eps)")
            issues.append("tal.py L233 未修复")
        else:
            print(f"  ⚠️  无法确认，请手动检查")
            issues.append("tal.py L233 状态未知")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"tal.py 检查失败: {e}")
    
    # 2. 检查 loss.py 中的 TaskAlignedAssigner 参数
    print("\n【检查2】ultralytics/utils/loss.py - TaskAlignedAssigner 参数")
    try:
        with open('ultralytics/utils/loss.py', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 查找 TaskAlignedAssigner 的初始化
        pattern = r'TaskAlignedAssigner\(topk=(\d+).*?alpha=([\d.]+).*?beta=([\d.]+)\)'
        matches = re.findall(pattern, content)
        
        if matches:
            for topk, alpha, beta in matches:
                print(f"  找到配置: topk={topk}, alpha={alpha}, beta={beta}")
                if int(topk) >= 20 and float(alpha) <= 0.5 and float(beta) <= 6.0:
                    print(f"    ✅ 参数已优化")
                else:
                    print(f"    ⚠️  参数可能未优化（预期: topk>=20, alpha<=0.5, beta<=6.0）")
                    issues.append(f"TaskAlignedAssigner 参数未优化: topk={topk}, alpha={alpha}, beta={beta}")
        else:
            print(f"  ⚠️  未找到 TaskAlignedAssigner 初始化")
            issues.append("未找到 TaskAlignedAssigner 配置")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"loss.py 检查失败: {e}")
    
    # 3. 检查 dataset.py L202
    print("\n【检查3】ultralytics/data/dataset.py L202 - np.concatenate 维度")
    try:
        with open('ultralytics/data/dataset.py', 'r', encoding='utf-8') as f:
            lines = f.readlines()
        
        # 查找包含 np.concatenate 和 lb["cls"] 的行
        found = False
        for i, line in enumerate(lines[195:210], start=196):  # 搜索 L196-L210
            if 'np.concatenate' in line and 'lb["cls"]' in line:
                print(f"  第{i}行: {line.strip()}")
                if '.reshape(-1, 1)' in line:
                    print(f"  ✅ 修复已应用：lb['cls'].reshape(-1, 1)")
                    found = True
                else:
                    print(f"  ❌ 修复未应用：缺少 .reshape(-1, 1)")
                    issues.append("dataset.py L202 未修复")
                    found = True
                break
        
        if not found:
            print(f"  ⚠️  未找到相关代码")
            issues.append("dataset.py concatenate 未找到")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"dataset.py 检查失败: {e}")
    
    # 4. 检查 YAML 配置
    print("\n【检查4】safe.yaml - 路径配置")
    try:
        with open('datasets/safe.yaml', 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 检查是否包含 Windows 路径
        if '\\' in content or 'C:' in content or 'D:' in content:
            print(f"  ❌ 包含 Windows 路径！")
            issues.append("safe.yaml 包含 Windows 路径")
        else:
            print(f"  ✅ 路径格式正确（无 Windows 路径）")
        
        # 检查 nc
        nc_match = re.search(r'nc:\s*(\d+)', content)
        if nc_match:
            nc = int(nc_match.group(1))
            print(f"  nc = {nc}")
            if nc == 8:
                print(f"    ✅ nc 正确")
            else:
                print(f"    ⚠️  nc={nc}，预期为8")
                issues.append(f"nc 不正确: {nc}")
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        issues.append(f"safe.yaml 检查失败: {e}")
    
    # 5. 总结
    print("\n" + "="*80)
    print("📊 检查结果")
    print("="*80)
    
    if not issues:
        print("✅ 所有关键修复已正确应用！")
        print("\n但训练仍然失败（Instances=0），可能原因：")
        print("  1. bbox 尺寸过小（<8×8像素），需要更激进的修复（gt_(-16.0)）")
        print("  2. 数据增强过度缩小目标")
        print("  3. 标签数据本身有问题")
    else:
        print(f"❌ 发现 {len(issues)} 个问题：")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\n请先修复上述问题，再重新训练！")
    
    print("="*80)
    return len(issues) == 0

if __name__ == '__main__':
    import sys
    success = check_all_critical_fixes()
    sys.exit(0 if success else 1)

