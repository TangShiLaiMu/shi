#!/usr/bin/env python3
"""
检查 yolov8-EdgeAware.yaml 配置是否合理
"""
import yaml

def check_yaml_config():
    print("="*80)
    print("🔍 检查 yolov8-EdgeAware.yaml 配置")
    print("="*80)
    
    yaml_path = 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    print("\n【全局参数】")
    print(f"  nc: {cfg.get('nc')}")
    print(f"  ft_coef: {cfg.get('ft_coef')}")
    print(f"  lamda: {cfg.get('lamda')}")
    print(f"  d0: {cfg.get('d0')}")
    print(f"  ec: {cfg.get('ec')}")
    
    print("\n【Backbone 配置检查】")
    backbone = cfg.get('backbone', [])
    
    issues = []
    
    # 检查第0层：OptimizedGSCNN_edge
    layer0 = backbone[0]
    print(f"\n  Layer 0: {layer0}")
    if 'OptimizedGSCNN_edge' in str(layer0):
        params = layer0[3]  # 参数列表
        print(f"    参数: {params}")
        print(f"    ⚠️  注意：OptimizedGSCNN_edge 的参数配置")
        print(f"    建议检查是否应该是 [64] 而不是 [64, 6, 2]")
        issues.append("OptimizedGSCNN_edge 参数可能不正确")
    
    # 检查第9层：FourierFittingLayer
    if len(backbone) > 9:
        layer9 = backbone[9]
        print(f"\n  Layer 9: {layer9}")
        if 'FourierFittingLayer' in str(layer9):
            inputs = layer9[0]  # 输入层
            params = layer9[3]  # 参数列表
            print(f"    输入层: {inputs}")
            print(f"    参数: {params}")
            if len(params) != 4:
                print(f"    ⚠️  参数数量不对，预期4个：[ft_coef, lamda, d0, ec]")
                issues.append("FourierFittingLayer 参数数量不对")
    
    # 检查第10层：EdgeFusion
    if len(backbone) > 10:
        layer10 = backbone[10]
        print(f"\n  Layer 10: {layer10}")
        if 'EdgeFusion' in str(layer10):
            input_layer = layer10[0]  # 输入层
            params = layer10[3]  # 参数列表
            print(f"    输入层: {input_layer}")
            print(f"    参数: {params}")
            print(f"    ⚠️  EdgeFusion 的第一个参数应该是输入通道数")
            print(f"    输入层8（P5）的输出通道是256，不是1024")
            issues.append("EdgeFusion 参数可能不正确（应该是256而不是1024）")
    
    print("\n【Head 配置检查】")
    head = cfg.get('head', [])
    
    # 检查 Detect 头
    detect_found = False
    ftinfer_found = False
    
    for i, layer in enumerate(head):
        if 'Detect' in str(layer) and 'FT' not in str(layer):
            print(f"\n  Detect 头（head层{i}）: {layer}")
            detect_found = True
        elif 'FTInfer' in str(layer):
            print(f"\n  FTInfer 头（head层{i}）: {layer}")
            ftinfer_found = True
    
    if not detect_found:
        print(f"  ❌ 未找到标准 Detect 头")
        issues.append("缺少标准 Detect 头")
    
    if not ftinfer_found:
        print(f"  ❌ 未找到 FTInfer 头")
        issues.append("缺少 FTInfer 头")
    
    print("\n" + "="*80)
    print("📊 配置检查结果")
    print("="*80)
    
    if issues:
        print(f"⚠️  发现 {len(issues)} 个潜在问题：")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\n建议：")
        print("  1. 修改 backbone[0]: [-1, 1, OptimizedGSCNN_edge, [64]]")
        print("  2. 修改 backbone[10]: [8, 1, EdgeFusion, [256, 128, False]]")
    else:
        print("✅ YAML 配置基本正确")
    
    print("="*80)

if __name__ == '__main__':
    try:
        check_yaml_config()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()


"""
检查 yolov8-EdgeAware.yaml 配置是否合理
"""
import yaml

def check_yaml_config():
    print("="*80)
    print("🔍 检查 yolov8-EdgeAware.yaml 配置")
    print("="*80)
    
    yaml_path = 'ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml'
    
    with open(yaml_path, 'r', encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    
    print("\n【全局参数】")
    print(f"  nc: {cfg.get('nc')}")
    print(f"  ft_coef: {cfg.get('ft_coef')}")
    print(f"  lamda: {cfg.get('lamda')}")
    print(f"  d0: {cfg.get('d0')}")
    print(f"  ec: {cfg.get('ec')}")
    
    print("\n【Backbone 配置检查】")
    backbone = cfg.get('backbone', [])
    
    issues = []
    
    # 检查第0层：OptimizedGSCNN_edge
    layer0 = backbone[0]
    print(f"\n  Layer 0: {layer0}")
    if 'OptimizedGSCNN_edge' in str(layer0):
        params = layer0[3]  # 参数列表
        print(f"    参数: {params}")
        print(f"    ⚠️  注意：OptimizedGSCNN_edge 的参数配置")
        print(f"    建议检查是否应该是 [64] 而不是 [64, 6, 2]")
        issues.append("OptimizedGSCNN_edge 参数可能不正确")
    
    # 检查第9层：FourierFittingLayer
    if len(backbone) > 9:
        layer9 = backbone[9]
        print(f"\n  Layer 9: {layer9}")
        if 'FourierFittingLayer' in str(layer9):
            inputs = layer9[0]  # 输入层
            params = layer9[3]  # 参数列表
            print(f"    输入层: {inputs}")
            print(f"    参数: {params}")
            if len(params) != 4:
                print(f"    ⚠️  参数数量不对，预期4个：[ft_coef, lamda, d0, ec]")
                issues.append("FourierFittingLayer 参数数量不对")
    
    # 检查第10层：EdgeFusion
    if len(backbone) > 10:
        layer10 = backbone[10]
        print(f"\n  Layer 10: {layer10}")
        if 'EdgeFusion' in str(layer10):
            input_layer = layer10[0]  # 输入层
            params = layer10[3]  # 参数列表
            print(f"    输入层: {input_layer}")
            print(f"    参数: {params}")
            print(f"    ⚠️  EdgeFusion 的第一个参数应该是输入通道数")
            print(f"    输入层8（P5）的输出通道是256，不是1024")
            issues.append("EdgeFusion 参数可能不正确（应该是256而不是1024）")
    
    print("\n【Head 配置检查】")
    head = cfg.get('head', [])
    
    # 检查 Detect 头
    detect_found = False
    ftinfer_found = False
    
    for i, layer in enumerate(head):
        if 'Detect' in str(layer) and 'FT' not in str(layer):
            print(f"\n  Detect 头（head层{i}）: {layer}")
            detect_found = True
        elif 'FTInfer' in str(layer):
            print(f"\n  FTInfer 头（head层{i}）: {layer}")
            ftinfer_found = True
    
    if not detect_found:
        print(f"  ❌ 未找到标准 Detect 头")
        issues.append("缺少标准 Detect 头")
    
    if not ftinfer_found:
        print(f"  ❌ 未找到 FTInfer 头")
        issues.append("缺少 FTInfer 头")
    
    print("\n" + "="*80)
    print("📊 配置检查结果")
    print("="*80)
    
    if issues:
        print(f"⚠️  发现 {len(issues)} 个潜在问题：")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")
        print("\n建议：")
        print("  1. 修改 backbone[0]: [-1, 1, OptimizedGSCNN_edge, [64]]")
        print("  2. 修改 backbone[10]: [8, 1, EdgeFusion, [256, 128, False]]")
    else:
        print("✅ YAML 配置基本正确")
    
    print("="*80)

if __name__ == '__main__':
    try:
        check_yaml_config()
    except Exception as e:
        print(f"\n❌ 检查失败：{e}")
        import traceback
        traceback.print_exc()

