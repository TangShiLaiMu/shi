#!/usr/bin/env python3
"""
深入分析两个labels目录的坐标差异
找出坐标不一致的原因
"""

from pathlib import Path
import numpy as np

print("=" * 80)
print("🔍 深入分析坐标差异")
print("=" * 80)

dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
dir2 = Path(r'F:\PPE1\train\labels')

# 获取共同文件
files1 = {f.name: f for f in dir1.glob('*.txt')}
files2 = {f.name: f for f in dir2.glob('*.txt')}
common_files = set(files1.keys()) & set(files2.keys())

print(f"\n分析前500个共同文件的坐标差异...")

coord_diffs = {
    'cx': [],
    'cy': [],
    'w': [],
    'h': []
}

coordinate_mismatch_samples = []

for fname in sorted(list(common_files)[:500]):
    try:
        with open(files1[fname], 'r') as f:
            lines1 = [l.strip().split() for l in f if l.strip()]
        with open(files2[fname], 'r') as f:
            lines2 = [l.strip().split() for l in f if l.strip()]
        
        # 如果bbox数量相同，逐个对比
        if len(lines1) == len(lines2):
            for bbox1, bbox2 in zip(lines1, lines2):
                if len(bbox1) >= 5 and len(bbox2) >= 5:
                    cx1, cy1, w1, h1 = map(float, bbox1[1:5])
                    cx2, cy2, w2, h2 = map(float, bbox2[1:5])
                    
                    diff_cx = abs(cx1 - cx2)
                    diff_cy = abs(cy1 - cy2)
                    diff_w = abs(w1 - w2)
                    diff_h = abs(h1 - h2)
                    
                    coord_diffs['cx'].append(diff_cx)
                    coord_diffs['cy'].append(diff_cy)
                    coord_diffs['w'].append(diff_w)
                    coord_diffs['h'].append(diff_h)
                    
                    # 记录差异较大的样本
                    if diff_cx > 0.01 or diff_cy > 0.01 or diff_w > 0.01 or diff_h > 0.01:
                        coordinate_mismatch_samples.append({
                            'file': fname,
                            'bbox1': bbox1,
                            'bbox2': bbox2,
                            'diff_cx': diff_cx,
                            'diff_cy': diff_cy,
                            'diff_w': diff_w,
                            'diff_h': diff_h
                        })
                        
    except Exception as e:
        pass

# 统计坐标差异
print(f"\n【坐标差异统计】")
for key, diffs in coord_diffs.items():
    if diffs:
        arr = np.array(diffs)
        print(f"\n{key.upper()} 差异:")
        print(f"  样本数: {len(diffs)}")
        print(f"  均值: {arr.mean():.6f}")
        print(f"  中位数: {np.median(arr):.6f}")
        print(f"  最大: {arr.max():.6f}")
        print(f"  标准差: {arr.std():.6f}")
        print(f"  >0.01: {(arr > 0.01).sum()} ({(arr > 0.01).sum()/len(diffs)*100:.1f}%)")
        print(f"  >0.05: {(arr > 0.05).sum()} ({(arr > 0.05).sum()/len(diffs)*100:.1f}%)")

# 检查是否有缩放模式
print(f"\n" + "=" * 80)
print(f"🔍 检查是否存在系统性缩放")
print("=" * 80)

# 检查坐标比例关系
if len(coord_diffs['cx']) > 0:
    # 重新加载数据，计算坐标比例
    ratios_cx = []
    ratios_cy = []
    ratios_w = []
    ratios_h = []
    
    for fname in sorted(list(common_files)[:100]):
        try:
            with open(files1[fname], 'r') as f:
                lines1 = [l.strip().split() for l in f if l.strip()]
            with open(files2[fname], 'r') as f:
                lines2 = [l.strip().split() for l in f if l.strip()]
            
            if len(lines1) == len(lines2) and len(lines1) > 0:
                for bbox1, bbox2 in zip(lines1, lines2):
                    if len(bbox1) >= 5 and len(bbox2) >= 5:
                        cx1, cy1, w1, h1 = map(float, bbox1[1:5])
                        cx2, cy2, w2, h2 = map(float, bbox2[1:5])
                        
                        if cx2 != 0: ratios_cx.append(cx1 / cx2)
                        if cy2 != 0: ratios_cy.append(cy1 / cy2)
                        if w2 != 0: ratios_w.append(w1 / w2)
                        if h2 != 0: ratios_h.append(h1 / h2)
        except:
            pass
    
    if ratios_cx:
        print(f"\n坐标比例 (目录1/目录2):")
        print(f"  cx比例: 均值={np.mean(ratios_cx):.6f}, 中位数={np.median(ratios_cx):.6f}")
        print(f"  cy比例: 均值={np.mean(ratios_cy):.6f}, 中位数={np.median(ratios_cy):.6f}")
        print(f"  w比例:  均值={np.mean(ratios_w):.6f}, 中位数={np.median(ratios_w):.6f}")
        print(f"  h比例:  均值={np.mean(ratios_h):.6f}, 中位数={np.median(ratios_h):.6f}")
        
        # 判断是否有固定缩放比例
        if 0.95 < np.median(ratios_w) < 1.05 and np.std(ratios_w) < 0.1:
            print(f"\n⚠️  宽度比例接近1.0，可能是精度差异")
        else:
            print(f"\n❌ 宽度比例不固定，可能是不同的转换算法")

# 显示差异样本
print(f"\n" + "=" * 80)
print(f"📋 坐标差异>0.01的样本（前10个）")
print("=" * 80)

for i, sample in enumerate(coordinate_mismatch_samples[:10], 1):
    print(f"\n【样本{i}】{sample['file']}")
    print(f"  目录1: cls={sample['bbox1'][0]} cx={sample['bbox1'][1]} cy={sample['bbox1'][2]} w={sample['bbox1'][3]} h={sample['bbox1'][4]}")
    print(f"  目录2: cls={sample['bbox2'][0]} cx={sample['bbox2'][1]} cy={sample['bbox2'][2]} w={sample['bbox2'][3]} h={sample['bbox2'][4]}")
    print(f"  差异: Δcx={sample['diff_cx']:.6f} Δcy={sample['diff_cy']:.6f} Δw={sample['diff_w']:.6f} Δh={sample['diff_h']:.6f}")

print(f"\n" + "=" * 80)
print(f"🔍 可能的原因分析")
print("=" * 80)

print("""
坐标不一致的可能原因：

1. 【图片尺寸不同】
   - 两次转换时使用的图片分辨率不同
   - 建议检查两个目录对应的images文件夹中同一张图片的分辨率

2. 【转换脚本不同】
   - 从polygon到bbox的转换算法不同
   - 一个用min-max包围盒，一个用旋转包围盒
   - 建议检查convert_all_splits_labelme.py和其他转换脚本

3. 【JSON来源不同】
   - 两次转换使用的原始JSON标注文件不同
   - 可能一个是原始标注，一个是修正后的标注

4. 【精度问题】
   - 不同工具的浮点精度不同
   - 但77个文件有明显差异，不太可能只是精度问题

建议操作：
1. 检查对应图片的分辨率是否一致
2. 查看原始JSON文件，确认polygon坐标
3. 手动验证几个样本，看哪个bbox更准确
4. 选择类别更完整且坐标更准确的目录上传到远程服务器
""")

print("=" * 80)


"""
深入分析两个labels目录的坐标差异
找出坐标不一致的原因
"""

from pathlib import Path
import numpy as np

print("=" * 80)
print("🔍 深入分析坐标差异")
print("=" * 80)

dir1 = Path(r'F:\PPE1\calibration_dataset\train\labels')
dir2 = Path(r'F:\PPE1\train\labels')

# 获取共同文件
files1 = {f.name: f for f in dir1.glob('*.txt')}
files2 = {f.name: f for f in dir2.glob('*.txt')}
common_files = set(files1.keys()) & set(files2.keys())

print(f"\n分析前500个共同文件的坐标差异...")

coord_diffs = {
    'cx': [],
    'cy': [],
    'w': [],
    'h': []
}

coordinate_mismatch_samples = []

for fname in sorted(list(common_files)[:500]):
    try:
        with open(files1[fname], 'r') as f:
            lines1 = [l.strip().split() for l in f if l.strip()]
        with open(files2[fname], 'r') as f:
            lines2 = [l.strip().split() for l in f if l.strip()]
        
        # 如果bbox数量相同，逐个对比
        if len(lines1) == len(lines2):
            for bbox1, bbox2 in zip(lines1, lines2):
                if len(bbox1) >= 5 and len(bbox2) >= 5:
                    cx1, cy1, w1, h1 = map(float, bbox1[1:5])
                    cx2, cy2, w2, h2 = map(float, bbox2[1:5])
                    
                    diff_cx = abs(cx1 - cx2)
                    diff_cy = abs(cy1 - cy2)
                    diff_w = abs(w1 - w2)
                    diff_h = abs(h1 - h2)
                    
                    coord_diffs['cx'].append(diff_cx)
                    coord_diffs['cy'].append(diff_cy)
                    coord_diffs['w'].append(diff_w)
                    coord_diffs['h'].append(diff_h)
                    
                    # 记录差异较大的样本
                    if diff_cx > 0.01 or diff_cy > 0.01 or diff_w > 0.01 or diff_h > 0.01:
                        coordinate_mismatch_samples.append({
                            'file': fname,
                            'bbox1': bbox1,
                            'bbox2': bbox2,
                            'diff_cx': diff_cx,
                            'diff_cy': diff_cy,
                            'diff_w': diff_w,
                            'diff_h': diff_h
                        })
                        
    except Exception as e:
        pass

# 统计坐标差异
print(f"\n【坐标差异统计】")
for key, diffs in coord_diffs.items():
    if diffs:
        arr = np.array(diffs)
        print(f"\n{key.upper()} 差异:")
        print(f"  样本数: {len(diffs)}")
        print(f"  均值: {arr.mean():.6f}")
        print(f"  中位数: {np.median(arr):.6f}")
        print(f"  最大: {arr.max():.6f}")
        print(f"  标准差: {arr.std():.6f}")
        print(f"  >0.01: {(arr > 0.01).sum()} ({(arr > 0.01).sum()/len(diffs)*100:.1f}%)")
        print(f"  >0.05: {(arr > 0.05).sum()} ({(arr > 0.05).sum()/len(diffs)*100:.1f}%)")

# 检查是否有缩放模式
print(f"\n" + "=" * 80)
print(f"🔍 检查是否存在系统性缩放")
print("=" * 80)

# 检查坐标比例关系
if len(coord_diffs['cx']) > 0:
    # 重新加载数据，计算坐标比例
    ratios_cx = []
    ratios_cy = []
    ratios_w = []
    ratios_h = []
    
    for fname in sorted(list(common_files)[:100]):
        try:
            with open(files1[fname], 'r') as f:
                lines1 = [l.strip().split() for l in f if l.strip()]
            with open(files2[fname], 'r') as f:
                lines2 = [l.strip().split() for l in f if l.strip()]
            
            if len(lines1) == len(lines2) and len(lines1) > 0:
                for bbox1, bbox2 in zip(lines1, lines2):
                    if len(bbox1) >= 5 and len(bbox2) >= 5:
                        cx1, cy1, w1, h1 = map(float, bbox1[1:5])
                        cx2, cy2, w2, h2 = map(float, bbox2[1:5])
                        
                        if cx2 != 0: ratios_cx.append(cx1 / cx2)
                        if cy2 != 0: ratios_cy.append(cy1 / cy2)
                        if w2 != 0: ratios_w.append(w1 / w2)
                        if h2 != 0: ratios_h.append(h1 / h2)
        except:
            pass
    
    if ratios_cx:
        print(f"\n坐标比例 (目录1/目录2):")
        print(f"  cx比例: 均值={np.mean(ratios_cx):.6f}, 中位数={np.median(ratios_cx):.6f}")
        print(f"  cy比例: 均值={np.mean(ratios_cy):.6f}, 中位数={np.median(ratios_cy):.6f}")
        print(f"  w比例:  均值={np.mean(ratios_w):.6f}, 中位数={np.median(ratios_w):.6f}")
        print(f"  h比例:  均值={np.mean(ratios_h):.6f}, 中位数={np.median(ratios_h):.6f}")
        
        # 判断是否有固定缩放比例
        if 0.95 < np.median(ratios_w) < 1.05 and np.std(ratios_w) < 0.1:
            print(f"\n⚠️  宽度比例接近1.0，可能是精度差异")
        else:
            print(f"\n❌ 宽度比例不固定，可能是不同的转换算法")

# 显示差异样本
print(f"\n" + "=" * 80)
print(f"📋 坐标差异>0.01的样本（前10个）")
print("=" * 80)

for i, sample in enumerate(coordinate_mismatch_samples[:10], 1):
    print(f"\n【样本{i}】{sample['file']}")
    print(f"  目录1: cls={sample['bbox1'][0]} cx={sample['bbox1'][1]} cy={sample['bbox1'][2]} w={sample['bbox1'][3]} h={sample['bbox1'][4]}")
    print(f"  目录2: cls={sample['bbox2'][0]} cx={sample['bbox2'][1]} cy={sample['bbox2'][2]} w={sample['bbox2'][3]} h={sample['bbox2'][4]}")
    print(f"  差异: Δcx={sample['diff_cx']:.6f} Δcy={sample['diff_cy']:.6f} Δw={sample['diff_w']:.6f} Δh={sample['diff_h']:.6f}")

print(f"\n" + "=" * 80)
print(f"🔍 可能的原因分析")
print("=" * 80)

print("""
坐标不一致的可能原因：

1. 【图片尺寸不同】
   - 两次转换时使用的图片分辨率不同
   - 建议检查两个目录对应的images文件夹中同一张图片的分辨率

2. 【转换脚本不同】
   - 从polygon到bbox的转换算法不同
   - 一个用min-max包围盒，一个用旋转包围盒
   - 建议检查convert_all_splits_labelme.py和其他转换脚本

3. 【JSON来源不同】
   - 两次转换使用的原始JSON标注文件不同
   - 可能一个是原始标注，一个是修正后的标注

4. 【精度问题】
   - 不同工具的浮点精度不同
   - 但77个文件有明显差异，不太可能只是精度问题

建议操作：
1. 检查对应图片的分辨率是否一致
2. 查看原始JSON文件，确认polygon坐标
3. 手动验证几个样本，看哪个bbox更准确
4. 选择类别更完整且坐标更准确的目录上传到远程服务器
""")

print("=" * 80)

