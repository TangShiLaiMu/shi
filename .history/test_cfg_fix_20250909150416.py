#!/usr/bin/env python3
"""
简单测试脚本来验证 cfg 修复是否有效
"""

try:
    from ultralytics.cfg import get_cfg, cfg2dict
    
    # 测试 cfg2dict 处理 None 的情况
    result = cfg2dict(None)
    print(f"cfg2dict(None) = {result}")
    assert isinstance(result, dict), "cfg2dict(None) 应该返回字典"
    
    # 测试 get_cfg 处理 None 的情况
    result2 = get_cfg(None)
    print(f"get_cfg(None) = {type(result2)}")
    
    print("✅ 配置加载修复测试通过！")
    
except Exception as e:
    print(f"❌ 测试失败: {e}")
    import traceback
    traceback.print_exc()
