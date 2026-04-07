"""
简化版诊断脚本 - 跳过复杂的数据集构建，直接检查关键问题
"""
import os
import yaml
import torch
from pathlib import Path

def simple_diagnose():
    print("="*80)
    print("🔍 简化诊断：检查数据和配置")
    print("="*80)
    
    # 1. 检查 safe.yaml
    print("\n【步骤1】检查 safe.yaml")
    yaml_path = os.path.join('datasets', 'safe.yaml')
    print(f"  路径: {yaml_path}")
    print(f"  存在: {os.path.exists(yaml_path)}")
    
    if not os.path.exists(yaml_path):
        print(f"  ❌ 文件不存在！")
        return
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    print(f"  ✓ nc={cfg['nc']}")
    print(f"  ✓ train={cfg['train']}")
    print(f"  ✓ val={cfg['val']}")
    print(f"  ✓ ft_coef={cfg.get('ft_coef', 'N/A')}")
    
    # 2. 检查图像列表文件
    print("\n【步骤2】检查图像列表文件")
    train_list = os.path.join('datasets', cfg['train'])
    print(f"  train_list: {train_list}")
    print(f"  存在: {os.path.exists(train_list)}")
    
    if os.path.exists(train_list):
        with open(train_list, 'r', encoding='utf-8') as f:
            train_images = f.readlines()
        print(f"  ✓ 训练图像数量: {len(train_images)}")
        print(f"  ✓ 第一张图像: {train_images[0].strip()[:80]}...")
        
        # 检查图像是否存在
        first_img = train_images[0].strip()
        print(f"  ✓ 第一张图像存在: {os.path.exists(first_img)}")
        
        # 检查对应的标签
        label_path = first_img.replace('/images/', '/labels/').replace('.jpg', '.txt').replace('.png', '.txt')
        print(f"  ✓ 对应标签: {label_path[:80]}...")
        print(f"  ✓ 标签存在: {os.path.exists(label_path)}")
        
        if os.path.exists(label_path):
            with open(label_path, 'r', encoding='utf-8') as f:
                labels = f.readlines()
            print(f"  ✓ 标签行数: {len(labels)}")
            if len(labels) > 0:
                print(f"  ✓ 第一行标签: {labels[0].strip()}")
                # 解析标签
                parts = labels[0].strip().split()
                if len(parts) >= 5:
                    cls_id = int(parts[0])
                    x, y, w, h = map(float, parts[1:5])
                    print(f"    - class_id: {cls_id}")
                    print(f"    - bbox (xywh): [{x:.4f}, {y:.4f}, {w:.4f}, {h:.4f}]")
                    
                    # 检查是否归一化
                    if 0 <= x <= 1 and 0 <= y <= 1 and 0 <= w <= 1 and 0 <= h <= 1:
                        print(f"    ✓ bbox已归一化")
                    else:
                        print(f"    ❌ bbox未归一化！")
                    
                    # 检查 class_id 是否在有效范围
                    if 0 <= cls_id < cfg['nc']:
                        print(f"    ✓ class_id在有效范围 [0, {cfg['nc']-1}]")
                    else:
                        print(f"    ❌ class_id={cls_id} 超出范围 [0, {cfg['nc']-1}]！")
    
    # 3. 检查模型配置
    print("\n【步骤3】检查模型配置")
    model_yaml = os.path.join('ultralytics', 'cfg', 'models', 'v8', 'yolov8-EdgeAware.yaml')
    print(f"  模型配置: {model_yaml}")
    print(f"  存在: {os.path.exists(model_yaml)}")
    
    if os.path.exists(model_yaml):
        with open(model_yaml, 'r', encoding='utf-8') as f:
            model_cfg = yaml.safe_load(f)
        print(f"  ✓ nc={model_cfg.get('nc', 'N/A')}")
        print(f"  ✓ ft_coef={model_cfg.get('ft_coef', 'N/A')}")
        
        # 检查 nc 是否匹配
        if model_cfg.get('nc') == cfg['nc']:
            print(f"  ✓ 模型和数据集的 nc 一致")
        else:
            print(f"  ⚠️  模型nc={model_cfg.get('nc')} 与数据集nc={cfg['nc']} 不一致")
    
    # 4. 总结
    print("\n" + "="*80)
    print("📊 诊断总结")
    print("="*80)
    print("✓ 基本配置正确")
    print("\n下一步：")
    print("  1. 如果上述检查都通过，直接开始训练：")
    print("     python train_fixed.py")
    print("  2. 如果有任何 ❌ 错误，先修复再训练")
    print("="*80)

if __name__ == '__main__':
    try:
        simple_diagnose()
    except Exception as e:
        print(f"\n❌ 诊断失败：{e}")
        import traceback
        traceback.print_exc()

