@echo off
chcp 65001 >nul
echo ============================================================
echo YOLOv8 傅里叶检测训练启动器
echo ============================================================
echo.

echo 请选择要使用的配置文件：
echo.
echo 1. 使用基础配置文件 (dataset_config.yaml)
echo 2. 使用完整配置文件 (dataset_config_complete.yaml) - 推荐
echo 3. 直接开始训练（使用完整配置）
echo 4. 退出
echo.

set /p choice="请输入选择 (1-4): "

if "%choice%"=="1" (
    echo.
    echo 使用基础配置文件 dataset_config.yaml
    echo 开始训练...
    python -m ultralytics train ^
        model=ultralytics/cfg/models/v8/yolov8.yaml ^
        data=dataset_config.yaml ^
        epochs=100 ^
        batch=16 ^
        imgsz=640 ^
        device=0 ^
        project=runs ^
        name=standard_detection ^
        pretrained=true ^
        optimizer=auto ^
        lr0=0.01 ^
        workers=0 ^
        weight_decay=0.0005 ^
        warmup_epochs=3.0 ^
        warmup_momentum=0.8 ^
        warmup_bias_lr=0.1 ^
        box=7.5 ^
        cls=0.5 ^
        dfl=1.5 ^
        pose=12.0 ^
        kobj=2.0 ^
        label_smoothing=0.0 ^
        nbs=64 ^
        overlap_mask=false ^
        mask_ratio=4 ^
        dropout=0.0 ^
        val=true ^
        plots=true ^
        exist_ok=true
) else if "%choice%"=="2" (
    echo.
    echo 使用完整配置文件 dataset_config_complete.yaml
    echo 开始训练...
    python -m ultralytics train ^
        model=ultralytics/cfg/models/v8/yolov8.yaml ^
        data=dataset_config_complete.yaml ^
        epochs=100 ^
        batch=16 ^
        imgsz=640 ^
        device=0 ^
        project=runs ^
        name=standard_detection ^
        pretrained=true ^
        optimizer=auto ^
        lr0=0.01 ^
        workers=0 ^
        weight_decay=0.0005 ^
        warmup_epochs=3.0 ^
        warmup_momentum=0.8 ^
        warmup_bias_lr=0.1 ^
        box=7.5 ^
        cls=0.5 ^
        dfl=1.5 ^
        pose=12.0 ^
        kobj=2.0 ^
        label_smoothing=0.0 ^
        nbs=64 ^
        overlap_mask=false ^
        mask_ratio=4 ^
        dropout=0.0 ^
        val=true ^
        plots=true ^
        exist_ok=true
) else if "%choice%"=="3" (
    echo.
    echo 直接开始训练...
    call train_fourier.bat
) else if "%choice%"=="4" (
    echo.
    echo 退出程序
    exit /b 0
) else (
    echo.
    echo 无效选择，请重新运行脚本
    pause
    exit /b 1
)

echo.
echo 训练完成！
echo 模型保存在: runs/standard_detection/weights/
echo.
pause
