#!/usr/bin/env python3
"""
快速检查YAML配置文件格式
"""
import yaml
from pathlib import Path

yaml_file = Path('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')

print(f"检查文件: {yaml_file}")
print(f"文件存在: {yaml_file.exists()}")

if yaml_file.exists():
    try:
        with open(yaml_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print(f"\n✅ YAML解析成功！")
        print(f"\n配置键:")
        for key in config.keys():
            print(f"  - {key}")
        
        if 'backbone' in config:
            print(f"\n✅ backbone存在，包含 {len(config['backbone'])} 层")
        else:
            print(f"\n❌ 缺少backbone键！")
        
        if 'head' in config:
            print(f"✅ head存在，包含 {len(config['head'])} 层")
        else:
            print(f"❌ 缺少head键！")
        
        if 'nc' in config:
            print(f"✅ nc={config['nc']}")
        else:
            print(f"❌ 缺少nc参数！")
            
    except Exception as e:
        print(f"\n❌ YAML解析失败: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"\n❌ 文件不存在！")

