#!/usr/bin/env python3
"""
快速检查YAML配置文件格式（无emoji版本）
"""
import yaml
from pathlib import Path

yaml_file = Path('ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml')

print(f"Checking file: {yaml_file}")
print(f"File exists: {yaml_file.exists()}")

if yaml_file.exists():
    try:
        with open(yaml_file, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        print(f"\n[OK] YAML parsed successfully!")
        print(f"\nConfiguration keys:")
        for key in config.keys():
            print(f"  - {key}")
        
        if 'backbone' in config:
            print(f"\n[OK] 'backbone' exists with {len(config['backbone'])} layers")
        else:
            print(f"\n[ERROR] Missing 'backbone' key!")
        
        if 'head' in config:
            print(f"[OK] 'head' exists with {len(config['head'])} layers")
        else:
            print(f"[ERROR] Missing 'head' key!")
        
        if 'nc' in config:
            print(f"[OK] nc={config['nc']}")
        else:
            print(f"[ERROR] Missing 'nc' parameter!")
        
        print("\n[SUCCESS] YAML file is valid!")
            
    except Exception as e:
        print(f"\n[ERROR] YAML parsing failed: {e}")
        import traceback
        traceback.print_exc()
else:
    print(f"\n[ERROR] File does not exist!")

