"""
快速测试：验证模块导入
"""
print("=" * 80)
print("🔍 测试模块导入...")
print("=" * 80)

try:
    from ultralytics import YOLO
    print("✅ ultralytics.YOLO 导入成功")
    
    from ultralytics.nn.modules.network.model3 import OptimizedGSCNN_edge
    print("✅ OptimizedGSCNN_edge 导入成功")
    
    from ultralytics.nn.modules.network.edge_fusion import EdgeFusion
    print("✅ EdgeFusion 导入成功")
    
    print("\n" + "=" * 80)
    print("✅ 所有模块导入成功！可以开始训练")
    print("=" * 80)
    
except Exception as e:
    print(f"\n❌ 导入失败: {e}")
    import traceback
    traceback.print_exc()






