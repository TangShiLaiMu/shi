"""
初始化BatchNorm的running statistics
通过前向传播训练集样本来更新running stats
"""
import torch
from ultralytics import YOLO
from tqdm import tqdm

def initialize_batchnorm_stats(model_path, data_yaml, num_samples=1000):
    """
    通过前向传播初始化BatchNorm的running statistics
    
    Args:
        model_path: 模型配置或权重路径
        data_yaml: 数据集配置
        num_samples: 用于初始化的样本数
    """
    print("=" * 80)
    print("🔧 初始化BatchNorm Running Statistics")
    print("=" * 80)
    
    # 加载模型
    model = YOLO(model_path)
    model.model.train()  # 设置为训练模式
    
    # 冻结所有参数，只更新BatchNorm的running stats
    for param in model.model.parameters():
        param.requires_grad = False
    
    # 准备数据
    from ultralytics.data import build_dataloader
    from ultralytics.cfg import get_cfg
    
    cfg = get_cfg()
    cfg.data = data_yaml
    cfg.batch = 16
    cfg.workers = 4
    
    # 构建dataloader
    train_loader = build_dataloader(cfg, batch=16, rank=-1, mode='train')
    
    print(f"\n使用{num_samples}个样本初始化BatchNorm running statistics...")
    
    processed = 0
    with torch.no_grad():
        for batch in tqdm(train_loader, desc="初始化BatchNorm"):
            if processed >= num_samples:
                break
                
            imgs = batch['img'].to('cuda')
            _ = model.model(imgs)
            
            processed += len(imgs)
    
    print(f"\n✅ 完成！已处理{processed}个样本")
    print("=" * 80)
    
    # 保存更新后的模型
    save_path = model_path.replace('.yaml', '_initialized.pt')
    torch.save(model.model.state_dict(), save_path)
    print(f"✅ 已保存到: {save_path}")
    
    return model

if __name__ == '__main__':
    initialize_batchnorm_stats(
        model_path='ultralytics/cfg/models/v8/yolov8-EdgeAware-FIXED.yaml',
        data_yaml='/root/autodl-tmp/ultralytics-main/datasets/safe_vanilla.yaml',
        num_samples=1000
    )






