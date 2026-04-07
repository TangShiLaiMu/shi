"""
检查数据集标注质量
"""
import yaml
import os
from pathlib import Path
import numpy as np

print("=" * 80)
print("🔍 数据集质量检查")
print("=" * 80)

# 读取数据配置
data_yaml = "/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml"

with open(data_yaml) as f:
    data = yaml.safe_load(f)

print("\n数据集配置:")
print(f"  类别数: {data['nc']}")
print(f"  类别名: {data['names']}")

# 检查训练数据
print("\n" + "=" * 80)
print("训练数据检查:")
print("=" * 80)

try:
    # 读取训练集路径
    train_txt = data['train']
    if not os.path.isabs(train_txt):
        train_txt = os.path.join(os.path.dirname(data_yaml), train_txt)
    
    print(f"\n训练集列表: {train_txt}")
    
    if os.path.exists(train_txt):
        with open(train_txt) as f:
            train_images = [line.strip() for line in f if line.strip()]
        
        print(f"  图片数量: {len(train_images)}")
        
        # 检查前10张图片的标注
        print("\n抽样检查前10张图片的标注:")
        
        bbox_counts = []
        class_counts = {i: 0 for i in range(data['nc'])}
        
        for i, img_path in enumerate(train_images[:10]):
            # 转换为标注文件路径
            label_path = img_path.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.png', '.txt')
            
            if os.path.exists(label_path):
                with open(label_path) as f:
                    labels = [line.strip().split() for line in f if line.strip()]
                
                bbox_counts.append(len(labels))
                
                print(f"\n  图片 {i+1}: {os.path.basename(img_path)}")
                print(f"    标注文件: {os.path.basename(label_path)}")
                print(f"    目标数量: {len(labels)}")
                
                if len(labels) > 0:
                    # 统计类别
                    for label in labels:
                        cls = int(label[0])
                        class_counts[cls] += 1
                        # 检查坐标范围
                        x, y, w, h = map(float, label[1:5])
                        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                            print(f"      ⚠️  异常坐标: cls={cls}, x={x:.4f}, y={y:.4f}, w={w:.4f}, h={h:.4f}")
                    
                    # 显示前3个标注
                    for j, label in enumerate(labels[:3]):
                        cls, x, y, w, h = map(float, label[:5])
                        print(f"      标注{j+1}: 类别={int(cls)}, 中心=({x:.3f},{y:.3f}), 尺寸=({w:.3f},{h:.3f})")
                else:
                    print(f"      ⚠️  空标注文件！")
            else:
                print(f"\n  图片 {i+1}: {os.path.basename(img_path)}")
                print(f"    ❌ 标注文件不存在: {label_path}")
                bbox_counts.append(0)
        
        print("\n" + "=" * 80)
        print("统计信息:")
        print("=" * 80)
        print(f"  平均每张图片目标数: {np.mean(bbox_counts):.2f}")
        print(f"  最少目标数: {min(bbox_counts)}")
        print(f"  最多目标数: {max(bbox_counts)}")
        
        print("\n类别分布:")
        for cls_id, count in class_counts.items():
            if count > 0:
                cls_name = data['names'][cls_id]
                print(f"  {cls_name} (类别{cls_id}): {count}个")
        
        # 诊断
        print("\n" + "=" * 80)
        print("诊断:")
        print("=" * 80)
        
        if np.mean(bbox_counts) < 1.0:
            print("  🔴 严重问题：平均每张图片目标数<1，标注可能有问题！")
        elif min(bbox_counts) == 0:
            print("  ⚠️  警告：存在空标注文件")
        else:
            print("  ✅ 标注数量正常")
        
        if sum(class_counts.values()) == 0:
            print("  🔴 严重问题：所有类别都是0，标注读取失败！")
        elif len([c for c in class_counts.values() if c > 0]) < data['nc']:
            missing_classes = [data['names'][i] for i, c in class_counts.items() if c == 0]
            print(f"  ⚠️  警告：缺少类别: {missing_classes}")
        else:
            print("  ✅ 类别分布正常")
            
    else:
        print(f"  ❌ 训练集列表文件不存在: {train_txt}")

except Exception as e:
    print(f"\n❌ 检查失败: {e}")
    import traceback
    traceback.print_exc()

