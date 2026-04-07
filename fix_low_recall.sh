#!/bin/bash
# 如果Epoch 5 Recall仍然<3%，运行此脚本调整参数

echo "================================================================================"
echo "🔧 修复低Recall问题：放宽TaskAlignedAssigner参数"
echo "================================================================================"

cd /root/autodl-tmp/ultralytics-main

# 备份当前版本
cp ultralytics/utils/loss.py ultralytics/utils/loss.py.backup_beta4.0

# 修改TaskAlignedAssigner参数
sed -i 's/topk=13, num_classes=self.nc, alpha=0.5, beta=4.0/topk=15, num_classes=self.nc, alpha=0.5, beta=3.0/' ultralytics/utils/loss.py

echo ""
echo "✅ 参数已修改："
echo "  topk: 13 → 15  (每个GT匹配更多anchor)"
echo "  beta: 4.0 → 3.0 (降低置信度阈值)"
echo ""
echo "备份文件: ultralytics/utils/loss.py.backup_beta4.0"
echo ""
echo "下一步："
echo "  1. 停止当前训练（如果还在运行）: pkill -f train_edgeaware"
echo "  2. 重新开始训练: python train_edgeaware_batch8.py"
echo ""





