@echo off
echo 🚀 激活conda环境并测试YOLOv8-EdgeAware配置...
call conda activate yolov8
if %ERRORLEVEL% neq 0 (
    echo ❌ 无法激活conda环境 yolov8
    pause
    exit /b 1
)

echo ✅ conda环境已激活
python test_model_loading.py

echo.
echo 📋 测试完成，按任意键退出...
pause
