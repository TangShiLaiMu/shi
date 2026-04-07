# ================================================================================
# 验证修复并重启训练 (PowerShell)
# ================================================================================

Write-Host "================================================================================" -ForegroundColor Cyan
Write-Host "🔍 验证 Loss & Assigner 修复" -ForegroundColor Cyan
Write-Host "================================================================================" -ForegroundColor Cyan

# 1. 重新安装包
Write-Host "`n1️⃣  重新安装 ultralytics 包..." -ForegroundColor Yellow
pip uninstall ultralytics -y
pip install -e .

# 2. 验证参数
Write-Host "`n2️⃣  验证参数..." -ForegroundColor Yellow
python check_assigner_params.py

# 3. 清理旧结果
Write-Host "`n3️⃣  清理旧训练结果..." -ForegroundColor Yellow
if (Test-Path "runs/detect/edgeaware_fixed") {
    Remove-Item -Recurse -Force "runs/detect/edgeaware_fixed"
    Write-Host "   ✅ 已删除旧结果" -ForegroundColor Green
}

# 4. 提示
Write-Host "`n================================================================================" -ForegroundColor Cyan
Write-Host "✅ 准备就绪！现在可以重新训练了。" -ForegroundColor Green
Write-Host "`n推荐命令:" -ForegroundColor Yellow
Write-Host "   python train_edgeaware_fixed.py" -ForegroundColor White
Write-Host "`n预期改善:" -ForegroundColor Yellow
Write-Host "   - Epoch 1 cls_loss: 4538 → <100" -ForegroundColor White
Write-Host "   - Epoch 1 Recall:   0.08% → >5%" -ForegroundColor White
Write-Host "   - mAP50:            0.00% → >1%" -ForegroundColor White
Write-Host "================================================================================" -ForegroundColor Cyan





