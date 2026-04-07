@echo off
chcp 65001 >nul
echo ============================================================
echo YOLOv8 傅里叶检测训练启动器
echo ============================================================
echo.

echo 请选择要使用的模型和配置：
echo.
echo 模型选择：
echo 1. 使用标准YOLOv8模型 (yolov8.yaml)
echo 2. 使用傅里叶检测模型 (yolov8-fourier.yaml) - 推荐
echo.
echo 配置文件选择：
echo A. 使用基础配置文件 (dataset_config.yaml)
echo B. 使用完整配置文件 (dataset_config_complete.yaml) - 推荐
echo.
echo 快速选择：
echo 3. 傅里叶模型 + 完整配置 (推荐组合)
echo 4. 退出
echo.

set /p choice="请输入选择 (1, 2, A, B, 3, 4): "

if "%choice%"=="1" (
    echo.
    echo 使用标准YOLOv8模型 yolov8.yaml
    echo 请选择配置文件 (A 或 B):
    set /p config="配置文件选择: "
    if /i "%config%"=="A" (
        call :train_standard dataset_config.yaml
    ) else if /i "%config%"=="B" (
        call :train_standard dataset_config_complete.yaml
    ) else (
        echo 无效选择，使用默认配置
        call :train_standard dataset_config.yaml
    )
) else if "%choice%"=="2" (
    echo.
    echo 使用傅里叶检测模型 yolov8-fourier.yaml
    echo 请选择配置文件 (A 或 B):
    set /p config="配置文件选择: "
    if /i "%config%"=="A" (
        call :train_fourier dataset_config.yaml
    ) else if /i "%config%"=="B" (
        call :train_fourier dataset_config_complete.yaml
    ) else (
        echo 无效选择，使用默认配置
        call :train_fourier dataset_config.yaml
    )
) else if "%choice%"=="3" (
    echo.
    echo 使用推荐组合：傅里叶模型 + 完整配置
    call :train_fourier dataset_config_complete.yaml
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
exit /b 0

:train_standard
echo.
echo 开始标准YOLOv8训练...
echo 模型: ultralytics/cfg/models/v8/yolov8.yaml
echo 数据: %1
echo.
python -m ultralytics train ^
    model=ultralytics/cfg/models/v8/yolov8.yaml ^
    data=%1 ^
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
goto :eof

:train_fourier
echo.
echo 开始傅里叶检测训练...
echo 模型: ultralytics/cfg/models/v8/yolov8-fourier.yaml
echo 数据: %1
echo.
python -m ultralytics train ^
    model=ultralytics/cfg/models/v8/yolov8-fourier.yaml ^
    data=%1 ^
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
goto :eof
