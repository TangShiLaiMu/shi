@echo off
REM ============================================================================
REM 清理PSD和Hard Mining实验相关文件
REM 这些文件会被移动到 _OLD_EXPERIMENTS 文件夹
REM ============================================================================

echo ================================================================================
echo 🧹 清理PSD和Hard Mining实验文件
echo ================================================================================
echo.

REM 创建备份目录
if not exist "_OLD_EXPERIMENTS" mkdir "_OLD_EXPERIMENTS"
if not exist "_OLD_EXPERIMENTS\psd" mkdir "_OLD_EXPERIMENTS\psd"
if not exist "_OLD_EXPERIMENTS\hard_mining" mkdir "_OLD_EXPERIMENTS\hard_mining"

echo 📦 移动PSD相关文件...
if exist "compute_class_psd_statistics.py" move "compute_class_psd_statistics.py" "_OLD_EXPERIMENTS\psd\"
if exist "ultralytics\utils\fourier_psd_loss.py" move "ultralytics\utils\fourier_psd_loss.py" "_OLD_EXPERIMENTS\psd\"
if exist "ANALYSIS_YOUR_PSD_RESULTS.md" move "ANALYSIS_YOUR_PSD_RESULTS.md" "_OLD_EXPERIMENTS\psd\"
if exist "RUN_PSD_NOW.md" move "RUN_PSD_NOW.md" "_OLD_EXPERIMENTS\psd\"
if exist "INTEGRATE_PSD_LOSS_GUIDE.md" move "INTEGRATE_PSD_LOSS_GUIDE.md" "_OLD_EXPERIMENTS\psd\"
if exist "FOURIER_PSD_ANALYSIS.md" move "FOURIER_PSD_ANALYSIS.md" "_OLD_EXPERIMENTS\psd\"
if exist "FIX_PSD_PATH.md" move "FIX_PSD_PATH.md" "_OLD_EXPERIMENTS\psd\"
if exist "run_psd_analysis.sh" move "run_psd_analysis.sh" "_OLD_EXPERIMENTS\psd\"
if exist "run_psd_analysis_fixed.py" move "run_psd_analysis_fixed.py" "_OLD_EXPERIMENTS\psd\"
if exist "class_psd_statistics.pth" move "class_psd_statistics.pth" "_OLD_EXPERIMENTS\psd\"
if exist "class_psd_analysis.png" move "class_psd_analysis.png" "_OLD_EXPERIMENTS\psd\"

echo.
echo 📦 移动Hard Mining相关文件...
if exist "diagnose_hard_mining.py" move "diagnose_hard_mining.py" "_OLD_EXPERIMENTS\hard_mining\"
if exist "RECALL_BOOST_GUIDE.md" move "RECALL_BOOST_GUIDE.md" "_OLD_EXPERIMENTS\hard_mining\"
if exist "FOURIER_RECALL_BOOST.md" move "FOURIER_RECALL_BOOST.md" "_OLD_EXPERIMENTS\hard_mining\"
if exist "START_RECALL_BOOST.sh" move "START_RECALL_BOOST.sh" "_OLD_EXPERIMENTS\hard_mining\"
if exist "IMPLEMENT_RECALL_BOOST.py" move "IMPLEMENT_RECALL_BOOST.py" "_OLD_EXPERIMENTS\hard_mining\"
if exist "FOURIER_RECALL_BOOST_COMPLETE.md" move "FOURIER_RECALL_BOOST_COMPLETE.md" "_OLD_EXPERIMENTS\hard_mining\"
if exist "FORCE_RESTART_HARD_MINING.sh" move "FORCE_RESTART_HARD_MINING.sh" "_OLD_EXPERIMENTS\hard_mining\"
if exist "test_hard_mining.sh" move "test_hard_mining.sh" "_OLD_EXPERIMENTS\hard_mining\"
if exist "quick_test_hard_mining.sh" move "quick_test_hard_mining.sh" "_OLD_EXPERIMENTS\hard_mining\"

echo.
echo ================================================================================
echo ✅ 清理完成！
echo ================================================================================
echo.
echo 📂 备份位置: _OLD_EXPERIMENTS\
echo    - _OLD_EXPERIMENTS\psd\          (PSD相关文件)
echo    - _OLD_EXPERIMENTS\hard_mining\  (Hard Mining相关文件)
echo.
echo 💡 如果需要恢复，可以从_OLD_EXPERIMENTS文件夹复制回来
echo.
pause
