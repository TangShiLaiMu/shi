"""
快速验证所有EdgeAware修复是否已正确应用
"""
import re
from pathlib import Path

def check_fix(file_path, pattern, fix_name, line_hint=""):
    """检查单个修复是否已应用"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        if re.search(pattern, content, re.MULTILINE):
            print(f"  ✅ {fix_name}")
            return True
        else:
            print(f"  ❌ {fix_name}")
            if line_hint:
                print(f"     提示：{line_hint}")
            return False
    except FileNotFoundError:
        print(f"  ⚠️  文件未找到：{file_path}")
        return False
    except Exception as e:
        print(f"  ❌ 检查失败：{e}")
        return False

def main():
    print("="*80)
    print("🔍 EdgeAware修复验证")
    print("="*80)
    
    fixes_status = []
    
    # 1. TaskAlignedAssigner参数优化
    print("\n【修复1】TaskAlignedAssigner参数优化")
    fixes_status.append(check_fix(
        "ultralytics/utils/loss.py",
        r"def __init__\(self, model, tal_topk=20",
        "tal_topk默认值改为20",
        "应在L169附近"
    ))
    fixes_status.append(check_fix(
        "ultralytics/utils/loss.py",
        r"TaskAlignedAssigner\(.*alpha=0\.3.*beta=4\.0",
        "alpha=0.3, beta=4.0",
        "应在L201附近"
    ))
    
    # 2. 数据加载器维度修复
    print("\n【修复2】数据加载器维度修复")
    fixes_status.append(check_fix(
        "ultralytics/data/dataset.py",
        r'lb\["cls"\]\.reshape\(-1, 1\)',
        "np.concatenate维度修复",
        "应在L202附近"
    ))
    
    # 3. 双检测头输出过滤
    print("\n【修复3】双检测头输出过滤")
    fixes_status.append(check_fix(
        "ultralytics/utils/loss.py",
        r"if isinstance\(feats, list\) and len\(feats\) == 6:",
        "双检测头过滤（6→3）",
        "应在__call__方法开头（L235附近）"
    ))
    
    # 4. FTInfer输出格式
    print("\n【修复4】FTInfer输出格式修正")
    fixes_status.append(check_fix(
        "ultralytics/nn/modules/network/Filter.py",
        r"if self\.training:[\s\S]{0,200}z\.append\(xi\)",
        "训练时保持[batch, ft_dim, H, W]格式",
        "应在forward方法中"
    ))
    
    # 5. FourierFittingLayer返回值
    print("\n【修复5】FourierFittingLayer返回值")
    fixes_status.append(check_fix(
        "ultralytics/nn/modules/fourier_fitting.py",
        r"return x\[-1\].*#.*返回原始",
        "返回原始P5特征",
        "应在文件末尾"
    ))
    
    # 6. 调试输出禁用
    print("\n【修复6】调试输出禁用")
    fixes_status.append(check_fix(
        "ultralytics/nn/modules/network/model3.py",
        r"VERBOSE\s*=\s*False",
        "model3.py调试输出已禁用",
        "应在文件开头"
    ))
    fixes_status.append(check_fix(
        "ultralytics/nn/modules/network/fourier_edge_generator.py",
        r"VERBOSE\s*=\s*False",
        "fourier_edge_generator.py调试输出已禁用",
        "应在文件开头"
    ))
    
    # 7. safe.yaml路径配置
    print("\n【修复7】safe.yaml路径配置")
    fixes_status.append(check_fix(
        "datasets/safe.yaml",
        r"train:\s+train_json\.txt",
        "使用相对路径（train_json.txt）",
        "避免路径拼接错误"
    ))
    
    # 8. 统计结果
    print("\n" + "="*80)
    total_fixes = len(fixes_status)
    applied_fixes = sum(fixes_status)
    print(f"📊 修复统计：{applied_fixes}/{total_fixes} 项已应用")
    print("="*80)
    
    if applied_fixes == total_fixes:
        print("\n✅ 所有修复已正确应用！可以开始训练。")
        print("\n建议步骤：")
        print("  1. 运行诊断：python deep_diagnose_assignment.py")
        print("  2. 检查模型：python check_model_forward.py")
        print("  3. 开始训练：python train_fixed.py")
        return 0
    else:
        print(f"\n⚠️  还有 {total_fixes - applied_fixes} 项修复未应用！")
        print("\n请检查上述标记为 ❌ 的项，并手动应用修复。")
        print("\n常见问题：")
        print("  - 文件路径错误（请确保在项目根目录运行）")
        print("  - 文件未保存（请确保编辑器已保存）")
        print("  - 代码合并冲突（请手动解决冲突）")
        return 1

if __name__ == '__main__':
    exit(main())

