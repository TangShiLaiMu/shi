# YOLOv8 傅里叶检测模型训练脚本
# PowerShell版本

Write-Host "============================================================" -ForegroundColor Green
Write-Host "YOLOv8 傅里叶检测模型训练脚本" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""

# 训练参数
$model = "ultralytics/cfg/models/v8/yolov8-fourier.yaml"
$data = "dataset_config_complete.yaml"
$epochs = 100
$batch = 16
$imgsz = 640
$device = 0
$project = "runs"
$name = "standard_detection"

Write-Host "训练参数:" -ForegroundColor Yellow
Write-Host "模型: $model" -ForegroundColor White
Write-Host "数据: $data" -ForegroundColor White
Write-Host "轮数: $epochs" -ForegroundColor White
Write-Host "批次: $batch" -ForegroundColor White
Write-Host "图像尺寸: $imgsz" -ForegroundColor White
Write-Host "设备: $device" -ForegroundColor White
Write-Host "项目: $project" -ForegroundColor White
Write-Host "名称: $name" -ForegroundColor White
Write-Host ""

# 检查Python和ultralytics是否可用
Write-Host "检查环境..." -ForegroundColor Cyan
try {
    $pythonVersion = python --version 2>&1
    Write-Host "Python版本: $pythonVersion" -ForegroundColor Green
} catch {
    Write-Host "错误: 未找到Python" -ForegroundColor Red
    exit 1
}

try {
    $ultraVersion = python -c "import ultralytics; print(ultralytics.__version__)" 2>&1
    Write-Host "Ultralytics版本: $ultraVersion" -ForegroundColor Green
} catch {
    Write-Host "错误: 未找到ultralytics包" -ForegroundColor Red
    Write-Host "请运行: pip install ultralytics" -ForegroundColor Yellow
    exit 1
}

# 检查配置文件
if (-not (Test-Path $data)) {
    Write-Host "错误: 数据集配置文件 $data 不存在" -ForegroundColor Red
    Write-Host "请确保 dataset_config_complete.yaml 文件存在" -ForegroundColor Yellow
    exit 1
}

if (-not (Test-Path $model)) {
    Write-Host "错误: 模型配置文件 $model 不存在" -ForegroundColor Red
    exit 1
}

Write-Host "环境检查完成" -ForegroundColor Green
Write-Host ""

# 构建训练命令
Write-Host "开始训练..." -ForegroundColor Cyan
$trainArgs = @(
    "-m", "ultralytics",
    "train",
    "model=$model",
    "data=$data",
    "epochs=$epochs",
    "batch=$batch",
    "imgsz=$imgsz",
    "device=$device",
    "project=$project",
    "name=$name",
    "pretrained=true",
    "optimizer=auto",
    "lr0=0.01",
    "workers=0",
    "weight_decay=0.0005",
    "warmup_epochs=3.0",
    "warmup_momentum=0.8",
    "warmup_bias_lr=0.1",
    "box=7.5",
    "cls=0.5",
    "dfl=1.5",
    "pose=12.0",
    "kobj=2.0",
    "label_smoothing=0.0",
    "nbs=64",
    "overlap_mask=false",
    "mask_ratio=4",
    "dropout=0.0",
    "val=true",
    "plots=true",
    "exist_ok=true"
)

Write-Host "执行命令: python $($trainArgs -join ' ')" -ForegroundColor Gray
Write-Host ""

try {
    # 执行训练
    $result = & python $trainArgs 2>&1
    
    if ($LASTEXITCODE -eq 0) {
        Write-Host "============================================================" -ForegroundColor Green
        Write-Host "训练成功完成！" -ForegroundColor Green
        Write-Host "============================================================" -ForegroundColor Green
        Write-Host ""
        Write-Host "模型保存在: $project/$name/weights/" -ForegroundColor Green
        Write-Host ""
        
        # 显示训练输出
        Write-Host "训练输出:" -ForegroundColor Cyan
        Write-Host $result -ForegroundColor White
    } else {
        Write-Host "============================================================" -ForegroundColor Red
        Write-Host "训练失败！退出代码: $LASTEXITCODE" -ForegroundColor Red
        Write-Host "============================================================" -ForegroundColor Red
        Write-Host ""
        Write-Host "错误输出:" -ForegroundColor Red
        Write-Host $result -ForegroundColor Red
    }
    
} catch {
    Write-Host "执行训练时发生错误: $_" -ForegroundColor Red
}

Write-Host ""
Write-Host "按任意键退出..." -ForegroundColor Yellow
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
