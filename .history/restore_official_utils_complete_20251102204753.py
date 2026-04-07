#!/usr/bin/env python3
"""
完整修复流程：替换官方utils文件并修复tasks.py
"""
import shutil
from pathlib import Path
import subprocess

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def step1_replace_utils():
    """步骤1: 替换loss.py和tal.py为官方版本"""
    print("\n" + "=" * 80)
    print("📦 步骤1: 替换 loss.py 和 tal.py 为官方版本")
    print("=" * 80)
    
    if not OFFICIAL_DIR.exists():
        print(f"❌ 官方版本目录不存在: {OFFICIAL_DIR}")
        return False
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.backup"
        
        if not src.exists():
            print(f"❌ 官方文件不存在: {src}")
            return False
        
        # 备份
        if dst.exists():
            shutil.copy2(dst, backup)
            print(f"  ✅ 备份: {filename}")
        
        # 替换
        shutil.copy2(src, dst)
        print(f"  ✅ 替换: {filename}")
    
    return True

def step2_fix_tasks():
    """步骤2: 修复tasks.py支持双检测头"""
    print("\n" + "=" * 80)
    print("🔧 步骤2: 修复 tasks.py 支持双检测头")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份
    backup = tasks_file.parent / "tasks.py.backup"
    shutil.copy2(tasks_file, backup)
    print(f"  ✅ 备份: tasks.py")
    
    modified = False
    
    # 修复1: 移除 detect_only=True 参数（与官方loss.py不兼容）
    old_init_criterion = "v8DetectionLoss(self, detect_only=True)"
    new_init_criterion = "v8DetectionLoss(self)"
    
    if old_init_criterion in content:
        content = content.replace(old_init_criterion, new_init_criterion)
        print(f"  ✅ 修复: 移除 detect_only=True 参数")
        modified = True
    else:
        print(f"  ℹ️  未找到 detect_only=True（可能已修复）")
    
    # 修复1.5: 确保有双检测头初始化的处理逻辑
    if "临时调整顺序以确保 v8DetectionLoss 使用 Detect 头" not in content:
        print(f"  ⚠️  缺少双检测头初始化逻辑（v8DetectionLoss 访问 FTInfer 会报错）")
        print(f"     这个修复需要手动添加，建议查看最新的 tasks.py")
    else:
        print(f"  ✅ 双检测头初始化逻辑已存在")
    
    # 修复2: 添加双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        target = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
        
        fix_code = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
            detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
            if len(detect_modules) >= 2:
                print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                raw_preds_for_loss = raw_preds_for_loss[:3]

"""
        
        if target in content:
            content = content.replace(target, fix_code + target)
            print(f"  ✅ 修复: 添加双检测头过滤逻辑")
            modified = True
        else:
            print("  ⚠️  未找到插入点（双检测头过滤）")
    else:
        print(f"  ✅ 双检测头过滤已存在")
    
    # 写入修复后的内容
    if modified:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✅ 修复完成: tasks.py")
    
    return True

def step3_clean_cache():
    """步骤3: 清理缓存文件"""
    print("\n" + "=" * 80)
    print("🧹 步骤3: 清理缓存文件")
    print("=" * 80)
    
    cache_patterns = [
        WORK_DIR / "datasets" / "*.cache",
        Path("/root/autodl-tmp/calibration_dataset/train/labels.cache"),
        Path("/root/autodl-tmp/calibration_dataset/valid/labels.cache"),
    ]
    
    import glob
    
    for pattern in cache_patterns:
        if '*' in str(pattern):
            # 处理通配符
            for cache_file in glob.glob(str(pattern)):
                Path(cache_file).unlink(missing_ok=True)
                print(f"  ✅ 删除: {cache_file}")
        else:
            # 处理单个文件
            pattern.unlink(missing_ok=True)
            if not pattern.exists():
                print(f"  ✅ 删除: {pattern}")

def step4_create_train_script():
    """步骤4: 创建/更新训练脚本"""
    print("\n" + "=" * 80)
    print("📝 步骤4: 检查训练脚本")
    print("=" * 80)
    
    train_script = WORK_DIR / "train_yolov8n_pure_fixed.py"
    
    script_content = '''#!/usr/bin/env python3
"""
修复后的YOLOv8n训练脚本
使用官方loss.py和tal.py，保留tasks.py的双检测头支持
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 训练 (官方loss+tal，修复后的tasks)")
    print("=" * 80)
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=5,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_pure_fixed',
        exist_ok=True,
        cache=False,
        # 基础学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        # 数据增强 - 使用保守参数
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
    )
    
    print("\\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
'''
    
    with open(train_script, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"  ✅ 创建/更新: {train_script.name}")

def main():
    print("=" * 80)
    print("🚀 完整修复流程")
    print("=" * 80)
    print("将执行以下步骤:")
    print("  1. 替换 loss.py 和 tal.py 为官方版本")
    print("  2. 修复 tasks.py 支持双检测头")
    print("  3. 清理缓存文件")
    print("  4. 创建训练脚本")
    print("=" * 80)
    
    # 执行步骤
    if not step1_replace_utils():
        print("\n❌ 步骤1失败，终止")
        return
    
    if not step2_fix_tasks():
        print("\n❌ 步骤2失败，终止")
        return
    
    step3_clean_cache()
    step4_create_train_script()
    
    # 总结
    print("\n" + "=" * 80)
    print("✅ 完整修复流程执行完成！")
    print("=" * 80)
    print("\n📋 文件变更:")
    print("  • ultralytics/utils/loss.py (已替换为官方版本)")
    print("  • ultralytics/utils/tal.py (已替换为官方版本)")
    print("  • ultralytics/nn/tasks.py (已添加双检测头支持)")
    print("\n🗑️  缓存清理:")
    print("  • datasets/*.cache")
    print("  • calibration_dataset/**/labels.cache")
    print("\n📝 训练脚本:")
    print("  • train_yolov8n_pure_fixed.py (已创建)")
    print("\n🎯 下一步:")
    print("  1. 先测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
    print("  2. 如果成功，再测试EdgeAware: python train_edgeaware_fixed.py")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()


完整修复流程：替换官方utils文件并修复tasks.py
"""
import shutil
from pathlib import Path
import subprocess

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def step1_replace_utils():
    """步骤1: 替换loss.py和tal.py为官方版本"""
    print("\n" + "=" * 80)
    print("📦 步骤1: 替换 loss.py 和 tal.py 为官方版本")
    print("=" * 80)
    
    if not OFFICIAL_DIR.exists():
        print(f"❌ 官方版本目录不存在: {OFFICIAL_DIR}")
        return False
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.backup"
        
        if not src.exists():
            print(f"❌ 官方文件不存在: {src}")
            return False
        
        # 备份
        if dst.exists():
            shutil.copy2(dst, backup)
            print(f"  ✅ 备份: {filename}")
        
        # 替换
        shutil.copy2(src, dst)
        print(f"  ✅ 替换: {filename}")
    
    return True

def step2_fix_tasks():
    """步骤2: 修复tasks.py支持双检测头"""
    print("\n" + "=" * 80)
    print("🔧 步骤2: 修复 tasks.py 支持双检测头")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份
    backup = tasks_file.parent / "tasks.py.backup"
    shutil.copy2(tasks_file, backup)
    print(f"  ✅ 备份: tasks.py")
    
    modified = False
    
    # 修复1: 移除 detect_only=True 参数（与官方loss.py不兼容）
    old_init_criterion = "v8DetectionLoss(self, detect_only=True)"
    new_init_criterion = "v8DetectionLoss(self)"
    
    if old_init_criterion in content:
        content = content.replace(old_init_criterion, new_init_criterion)
        print(f"  ✅ 修复: 移除 detect_only=True 参数")
        modified = True
    else:
        print(f"  ℹ️  未找到 detect_only=True（可能已修复）")
    
    # 修复1.5: 确保有双检测头初始化的处理逻辑
    if "临时调整顺序以确保 v8DetectionLoss 使用 Detect 头" not in content:
        print(f"  ⚠️  缺少双检测头初始化逻辑（v8DetectionLoss 访问 FTInfer 会报错）")
        print(f"     这个修复需要手动添加，建议查看最新的 tasks.py")
    else:
        print(f"  ✅ 双检测头初始化逻辑已存在")
    
    # 修复2: 添加双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        target = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
        
        fix_code = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
            detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
            if len(detect_modules) >= 2:
                print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                raw_preds_for_loss = raw_preds_for_loss[:3]

"""
        
        if target in content:
            content = content.replace(target, fix_code + target)
            print(f"  ✅ 修复: 添加双检测头过滤逻辑")
            modified = True
        else:
            print("  ⚠️  未找到插入点（双检测头过滤）")
    else:
        print(f"  ✅ 双检测头过滤已存在")
    
    # 写入修复后的内容
    if modified:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✅ 修复完成: tasks.py")
    
    return True

def step3_clean_cache():
    """步骤3: 清理缓存文件"""
    print("\n" + "=" * 80)
    print("🧹 步骤3: 清理缓存文件")
    print("=" * 80)
    
    cache_patterns = [
        WORK_DIR / "datasets" / "*.cache",
        Path("/root/autodl-tmp/calibration_dataset/train/labels.cache"),
        Path("/root/autodl-tmp/calibration_dataset/valid/labels.cache"),
    ]
    
    import glob
    
    for pattern in cache_patterns:
        if '*' in str(pattern):
            # 处理通配符
            for cache_file in glob.glob(str(pattern)):
                Path(cache_file).unlink(missing_ok=True)
                print(f"  ✅ 删除: {cache_file}")
        else:
            # 处理单个文件
            pattern.unlink(missing_ok=True)
            if not pattern.exists():
                print(f"  ✅ 删除: {pattern}")

def step4_create_train_script():
    """步骤4: 创建/更新训练脚本"""
    print("\n" + "=" * 80)
    print("📝 步骤4: 检查训练脚本")
    print("=" * 80)
    
    train_script = WORK_DIR / "train_yolov8n_pure_fixed.py"
    
    script_content = '''#!/usr/bin/env python3
"""
修复后的YOLOv8n训练脚本
使用官方loss.py和tal.py，保留tasks.py的双检测头支持
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 训练 (官方loss+tal，修复后的tasks)")
    print("=" * 80)
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=5,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_pure_fixed',
        exist_ok=True,
        cache=False,
        # 基础学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        # 数据增强 - 使用保守参数
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
    )
    
    print("\\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
'''
    
    with open(train_script, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"  ✅ 创建/更新: {train_script.name}")

def main():
    print("=" * 80)
    print("🚀 完整修复流程")
    print("=" * 80)
    print("将执行以下步骤:")
    print("  1. 替换 loss.py 和 tal.py 为官方版本")
    print("  2. 修复 tasks.py 支持双检测头")
    print("  3. 清理缓存文件")
    print("  4. 创建训练脚本")
    print("=" * 80)
    
    # 执行步骤
    if not step1_replace_utils():
        print("\n❌ 步骤1失败，终止")
        return
    
    if not step2_fix_tasks():
        print("\n❌ 步骤2失败，终止")
        return
    
    step3_clean_cache()
    step4_create_train_script()
    
    # 总结
    print("\n" + "=" * 80)
    print("✅ 完整修复流程执行完成！")
    print("=" * 80)
    print("\n📋 文件变更:")
    print("  • ultralytics/utils/loss.py (已替换为官方版本)")
    print("  • ultralytics/utils/tal.py (已替换为官方版本)")
    print("  • ultralytics/nn/tasks.py (已添加双检测头支持)")
    print("\n🗑️  缓存清理:")
    print("  • datasets/*.cache")
    print("  • calibration_dataset/**/labels.cache")
    print("\n📝 训练脚本:")
    print("  • train_yolov8n_pure_fixed.py (已创建)")
    print("\n🎯 下一步:")
    print("  1. 先测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
    print("  2. 如果成功，再测试EdgeAware: python train_edgeaware_fixed.py")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()


完整修复流程：替换官方utils文件并修复tasks.py
"""
import shutil
from pathlib import Path
import subprocess

# 路径配置
WORK_DIR = Path("/root/autodl-tmp/ultralytics-main")
OFFICIAL_DIR = Path("/root/autodl-tmp/ultralytics-main/ultralytics-8.2.88")

def step1_replace_utils():
    """步骤1: 替换loss.py和tal.py为官方版本"""
    print("\n" + "=" * 80)
    print("📦 步骤1: 替换 loss.py 和 tal.py 为官方版本")
    print("=" * 80)
    
    if not OFFICIAL_DIR.exists():
        print(f"❌ 官方版本目录不存在: {OFFICIAL_DIR}")
        return False
    
    files = ["loss.py", "tal.py"]
    
    for filename in files:
        src = OFFICIAL_DIR / "ultralytics" / "utils" / filename
        dst = WORK_DIR / "ultralytics" / "utils" / filename
        backup = dst.parent / f"{filename}.backup"
        
        if not src.exists():
            print(f"❌ 官方文件不存在: {src}")
            return False
        
        # 备份
        if dst.exists():
            shutil.copy2(dst, backup)
            print(f"  ✅ 备份: {filename}")
        
        # 替换
        shutil.copy2(src, dst)
        print(f"  ✅ 替换: {filename}")
    
    return True

def step2_fix_tasks():
    """步骤2: 修复tasks.py支持双检测头"""
    print("\n" + "=" * 80)
    print("🔧 步骤2: 修复 tasks.py 支持双检测头")
    print("=" * 80)
    
    tasks_file = WORK_DIR / "ultralytics/nn/tasks.py"
    
    with open(tasks_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 备份
    backup = tasks_file.parent / "tasks.py.backup"
    shutil.copy2(tasks_file, backup)
    print(f"  ✅ 备份: tasks.py")
    
    modified = False
    
    # 修复1: 移除 detect_only=True 参数（与官方loss.py不兼容）
    old_init_criterion = "v8DetectionLoss(self, detect_only=True)"
    new_init_criterion = "v8DetectionLoss(self)"
    
    if old_init_criterion in content:
        content = content.replace(old_init_criterion, new_init_criterion)
        print(f"  ✅ 修复: 移除 detect_only=True 参数")
        modified = True
    else:
        print(f"  ℹ️  未找到 detect_only=True（可能已修复）")
    
    # 修复1.5: 确保有双检测头初始化的处理逻辑
    if "临时调整顺序以确保 v8DetectionLoss 使用 Detect 头" not in content:
        print(f"  ⚠️  缺少双检测头初始化逻辑（v8DetectionLoss 访问 FTInfer 会报错）")
        print(f"     这个修复需要手动添加，建议查看最新的 tasks.py")
    else:
        print(f"  ✅ 双检测头初始化逻辑已存在")
    
    # 修复2: 添加双检测头过滤逻辑
    if "🔧 双检测头修复" not in content:
        target = """        # 检查是否使用了ShapeAwareDetectionLoss，需要传递额外的shape_results参数"""
        
        fix_code = """        # 🔧 双检测头修复: 如果有6个输出(Detect+FTInfer各3个尺度)，只使用前3个(Detect)
        # EdgeAware模型会有两个检测头：Detect (3个尺度) + FTInfer (3个尺度)
        # 标准的 v8DetectionLoss 只需要处理 Detect 头的输出
        if isinstance(raw_preds_for_loss, list) and len(raw_preds_for_loss) == 6:
            # 检查是否确实是双检测头场景（通过检查模型是否有两个检测头）
            detect_modules = [m for m in self.model.modules() if m.__class__.__name__ in ('Detect', 'FTInfer')]
            if len(detect_modules) >= 2:
                print("⚠️  检测到双检测头模型(Detect+FTInfer)，只使用前3个输出(Detect头)计算loss")
                raw_preds_for_loss = raw_preds_for_loss[:3]

"""
        
        if target in content:
            content = content.replace(target, fix_code + target)
            print(f"  ✅ 修复: 添加双检测头过滤逻辑")
            modified = True
        else:
            print("  ⚠️  未找到插入点（双检测头过滤）")
    else:
        print(f"  ✅ 双检测头过滤已存在")
    
    # 写入修复后的内容
    if modified:
        with open(tasks_file, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"  ✅ 修复完成: tasks.py")
    
    return True

def step3_clean_cache():
    """步骤3: 清理缓存文件"""
    print("\n" + "=" * 80)
    print("🧹 步骤3: 清理缓存文件")
    print("=" * 80)
    
    cache_patterns = [
        WORK_DIR / "datasets" / "*.cache",
        Path("/root/autodl-tmp/calibration_dataset/train/labels.cache"),
        Path("/root/autodl-tmp/calibration_dataset/valid/labels.cache"),
    ]
    
    import glob
    
    for pattern in cache_patterns:
        if '*' in str(pattern):
            # 处理通配符
            for cache_file in glob.glob(str(pattern)):
                Path(cache_file).unlink(missing_ok=True)
                print(f"  ✅ 删除: {cache_file}")
        else:
            # 处理单个文件
            pattern.unlink(missing_ok=True)
            if not pattern.exists():
                print(f"  ✅ 删除: {pattern}")

def step4_create_train_script():
    """步骤4: 创建/更新训练脚本"""
    print("\n" + "=" * 80)
    print("📝 步骤4: 检查训练脚本")
    print("=" * 80)
    
    train_script = WORK_DIR / "train_yolov8n_pure_fixed.py"
    
    script_content = '''#!/usr/bin/env python3
"""
修复后的YOLOv8n训练脚本
使用官方loss.py和tal.py，保留tasks.py的双检测头支持
"""
import sys
sys.path.insert(0, '/root/autodl-tmp/ultralytics-main')

from ultralytics import YOLO

def main():
    print("=" * 80)
    print("🚀 YOLOv8n 训练 (官方loss+tal，修复后的tasks)")
    print("=" * 80)
    
    # 初始化模型
    model = YOLO('ultralytics/cfg/models/v8/yolov8n.yaml')
    
    # 训练参数
    results = model.train(
        data='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        epochs=5,
        batch=4,
        imgsz=640,
        device=0,
        workers=4,
        project='runs/detect',
        name='yolov8n_pure_fixed',
        exist_ok=True,
        cache=False,
        # 基础学习率参数
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=1.0,
        # 数据增强 - 使用保守参数
        mosaic=0.0,
        mixup=0.0,
        translate=0.0,
        scale=0.0,
        degrees=0.0,
        shear=0.0,
    )
    
    print("\\n" + "=" * 80)
    print("✅ 训练完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()
'''
    
    with open(train_script, 'w', encoding='utf-8') as f:
        f.write(script_content)
    
    print(f"  ✅ 创建/更新: {train_script.name}")

def main():
    print("=" * 80)
    print("🚀 完整修复流程")
    print("=" * 80)
    print("将执行以下步骤:")
    print("  1. 替换 loss.py 和 tal.py 为官方版本")
    print("  2. 修复 tasks.py 支持双检测头")
    print("  3. 清理缓存文件")
    print("  4. 创建训练脚本")
    print("=" * 80)
    
    # 执行步骤
    if not step1_replace_utils():
        print("\n❌ 步骤1失败，终止")
        return
    
    if not step2_fix_tasks():
        print("\n❌ 步骤2失败，终止")
        return
    
    step3_clean_cache()
    step4_create_train_script()
    
    # 总结
    print("\n" + "=" * 80)
    print("✅ 完整修复流程执行完成！")
    print("=" * 80)
    print("\n📋 文件变更:")
    print("  • ultralytics/utils/loss.py (已替换为官方版本)")
    print("  • ultralytics/utils/tal.py (已替换为官方版本)")
    print("  • ultralytics/nn/tasks.py (已添加双检测头支持)")
    print("\n🗑️  缓存清理:")
    print("  • datasets/*.cache")
    print("  • calibration_dataset/**/labels.cache")
    print("\n📝 训练脚本:")
    print("  • train_yolov8n_pure_fixed.py (已创建)")
    print("\n🎯 下一步:")
    print("  1. 先测试纯YOLOv8n: python train_yolov8n_pure_fixed.py")
    print("  2. 如果成功，再测试EdgeAware: python train_edgeaware_fixed.py")
    print("\n" + "=" * 80)

if __name__ == "__main__":
    main()

