"""
重启训练 - 使用新的TaskAlignedAssigner参数
topk: 13 → 20
beta: 4.0 → 2.5
"""
import os
import signal
import subprocess
import time

print("=" * 80)
print("🔧 重启训练 - 新TaskAlignedAssigner参数")
print("=" * 80)

print("\n📊 参数变化:")
print("  topk: 13 → 20  (大幅增加正样本)")
print("  beta: 4.0 → 2.5 (激进降低阈值)")
print("\n🎯 目标: 解决Recall下降问题（1.99% → 1.5%）")

# 停止当前训练
print("\n步骤1: 停止当前训练进程...")
try:
    result = subprocess.run(
        ["pkill", "-f", "train_edgeaware"],
        capture_output=True,
        text=True
    )
    if result.returncode == 0:
        print("  ✓ 已停止")
    else:
        print("  ℹ️  没有运行的训练进程")
except Exception as e:
    print(f"  ⚠️  停止失败: {e}")
    print("  请手动停止: pkill -f train_edgeaware")

time.sleep(2)

# 重新开始训练
print("\n步骤2: 启动新训练...")
print("=" * 80)

try:
    # 后台运行
    with open("training_new_params.log", "w") as log_file:
        process = subprocess.Popen(
            ["python", "train_edgeaware_batch8.py"],
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True  # 在新session中运行，不受父进程影响
        )
    
    print(f"✅ 训练已启动 (PID: {process.pid})")
    
except Exception as e:
    print(f"❌ 启动失败: {e}")
    print("\n手动启动命令:")
    print("  nohup python train_edgeaware_batch8.py > training_new_params.log 2>&1 &")
    exit(1)

print("\n" + "=" * 80)
print("监控命令:")
print("=" * 80)
print("  tail -f training_new_params.log")
print("  grep '🔍' training_new_params.log | tail -20")

print("\n" + "=" * 80)
print("关键观察点:")
print("=" * 80)
print("  Epoch 1: Recall应该>3% (如果仍<2%需要进一步调整)")
print("  Epoch 5: Recall应该>10%")
print("  Epoch 10: Recall应该>20%")
print("\n如果Epoch 1 Recall仍<2%:")
print("  → 可能需要测试baseline: python test_baseline_yolov8.py")





