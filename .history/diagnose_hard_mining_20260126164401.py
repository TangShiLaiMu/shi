"""
诊断Hard Sample Mining是否生效
"""

import sys
import importlib

print("="*80)
print("🔍 诊断 Hard Sample Mining 是否生效")
print("="*80)

# 1. 检查代码修改
print("\n步骤1: 检查代码是否包含Hard Mining逻辑...")
try:
    with open('ultralytics/utils/end_to_end_fourier_loss_improved.py', 'r', encoding='utf-8') as f:
        content = f.read()
        
    if 'pred_scores=pred_scores' in content:
        print("✅ 修改1: pred_scores传递 - 已存在")
    else:
        print("❌ 修改1: pred_scores传递 - 未找到")
        print("   → 代码可能被覆盖了！")
        sys.exit(1)
    
    if 'Hard Sample Mining' in content:
        print("✅ 修改2: Hard Sample Mining逻辑 - 已存在")
        
        # 统计Hard Mining代码行数
        hsm_lines = [line for line in content.split('\n') if 'hard' in line.lower() and 'sample' in line.lower()]
        print(f"   → 找到{len(hsm_lines)}行相关代码")
    else:
        print("❌ 修改2: Hard Sample Mining逻辑 - 未找到")
        sys.exit(1)

except Exception as e:
    print(f"❌ 读取文件失败: {e}")
    sys.exit(1)

# 2. 检查模块是否可以导入
print("\n步骤2: 尝试导入loss模块...")
try:
    # 清除缓存
    if 'ultralytics.utils.end_to_end_fourier_loss_improved' in sys.modules:
        del sys.modules['ultralytics.utils.end_to_end_fourier_loss_improved']
    
    from ultralytics.utils.end_to_end_fourier_loss_improved import ImprovedFourierDetectionLoss
    print("✅ ImprovedFourierDetectionLoss 导入成功")
    
    # 检查方法签名
    import inspect
    sig = inspect.signature(ImprovedFourierDetectionLoss._compute_fourier_loss_unified)
    params = list(sig.parameters.keys())
    
    if 'pred_scores' in params:
        print(f"✅ _compute_fourier_loss_unified 包含 pred_scores 参数")
        print(f"   → 完整参数列表: {params}")
    else:
        print(f"❌ _compute_fourier_loss_unified 缺少 pred_scores 参数")
        print(f"   → 当前参数: {params}")
        print(f"   → Python可能使用了旧的缓存！")
        sys.exit(1)

except Exception as e:
    print(f"❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# 3. 检查训练脚本
print("\n步骤3: 检查训练脚本配置...")
try:
    with open('train_yolov8n_fourier_NORMALIZED.py', 'r', encoding='utf-8') as f:
        train_content = f.read()
    
    # 检查是否使用了正确的配置文件
    if 'yolov8n-ft-separated' in train_content:
        print("✅ 使用 yolov8n-ft-separated 配置")
    else:
        print("⚠️  未明确指定配置文件")
    
    print("✅ 训练脚本检查完成")

except Exception as e:
    print(f"⚠️  训练脚本检查失败: {e}")

# 4. 总结
print("\n" + "="*80)
print("📊 诊断结果")
print("="*80)

print("\n✅ 代码修改正确，包含Hard Sample Mining逻辑")
print("\n⚠️  但训练结果完全相同，可能原因:")
print("   1. Python缓存问题 - 使用旧代码")
print("   2. pred_scores未正确传递到_compute_fourier_loss_unified")
print("   3. Hard Mining逻辑被跳过（例如pred_scores=None）")

print("\n🔧 解决方案:")
print("   1. 强制清除缓存:")
print("      find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true")
print("      find . -type f -name '*.pyc' -delete 2>/dev/null || true")
print("")
print("   2. 重启Python环境（如果在Jupyter）")
print("")  
print("   3. 在训练开始时添加调试输出:")
print("      在train脚本开头添加:")
print("      import sys")
print("      if 'ultralytics' in sys.modules:")
print("          for key in list(sys.modules.keys()):")
print("              if 'ultralytics' in key:")
print("                  del sys.modules[key]")
print("")
print("   4. 重新训练并检查日志:")
print("      python train_yolov8n_fourier_NORMALIZED.py 2>&1 | tee train.log")
print("      grep 'Hard Sample Mining' train.log")
print("")
print("      预期输出:")
print("      🎯 [Hard Sample Mining - Batch 1]:")
print("         - 总正样本: XXX")
print("         - 困难样本 (score < 0.6): XX (XX.X%)")
print("")
print("      如果没有此输出，说明:")
print("      - pred_scores=None（检查__call__中的传递）")
print("      - 或者代码没有被执行（缓存问题）")

print("\n" + "="*80)

