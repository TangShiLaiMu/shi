"""
深度诊断TaskAlignedAssigner为何失败
检查GT bbox格式、坐标范围、anchor points分布等
"""
import torch
import yaml
from pathlib import Path
from ultralytics.data import build_yolo_dataset
from ultralytics.data.utils import check_det_dataset
from ultralytics import YOLO

def diagnose_data_and_assignment():
    print("="*80)
    print("🔍 深度诊断：TaskAlignedAssigner正样本分配失败原因")
    print("="*80)
    
    # 1. 加载数据集配置
    print("\n【步骤1】加载数据集配置...")
    data_yaml = Path('datasets') / 'safe.yaml'  # 使用 Path 对象确保跨平台兼容
    with open(data_yaml, 'r', encoding='utf-8') as f:
        data_cfg = yaml.safe_load(f)
    
    data_cfg = check_det_dataset(data_cfg)
    print(f"  ✓ nc={data_cfg['nc']}, names={data_cfg['names'][:3]}...")
    
    # 2. 构建数据集
    print("\n【步骤2】构建训练数据集...")
    from ultralytics.utils import DEFAULT_CFG
    args = DEFAULT_CFG.copy()
    args.update({'data': str(data_yaml)})  # 转换为字符串
    
    dataset = build_yolo_dataset(
        args, 
        data_cfg['train'], 
        batch=1,
        data=data_cfg,
        mode='train',
        rect=False
    )
    print(f"  ✓ 数据集大小: {len(dataset)} 张图像")
    
    # 3. 检查前5个batch的标签格式
    print("\n【步骤3】检查标签格式（前5个有目标的样本）...")
    checked = 0
    for i in range(min(100, len(dataset))):
        sample = dataset[i]
        labels = sample.get('cls', None)
        bboxes = sample.get('bboxes', None)
        
        if labels is None or len(labels) == 0:
            continue
            
        checked += 1
        if checked <= 5:
            print(f"\n  样本 {i}:")
            print(f"    图像形状: {sample['img'].shape}")
            print(f"    目标数量: {len(labels)}")
            print(f"    类别ID: {labels[:5] if len(labels) > 5 else labels}")
            print(f"    Bbox格式: {bboxes.shape if hasattr(bboxes, 'shape') else 'N/A'}")
            print(f"    Bbox示例: {bboxes[0] if len(bboxes) > 0 else 'N/A'}")
            print(f"    Bbox值域: x∈[{bboxes[:, 0].min():.4f}, {bboxes[:, 0].max():.4f}], "
                  f"y∈[{bboxes[:, 1].min():.4f}, {bboxes[:, 1].max():.4f}], "
                  f"w∈[{bboxes[:, 2].min():.4f}, {bboxes[:, 2].max():.4f}], "
                  f"h∈[{bboxes[:, 3].min():.4f}, {bboxes[:, 3].max():.4f}]")
            
            # 检查是否是xywh归一化格式
            if bboxes[:, 0].max() <= 1.0 and bboxes[:, 2].max() <= 1.0:
                print(f"    ✓ bbox格式看起来正确：归一化xywh")
            else:
                print(f"    ❌ bbox格式异常：坐标超出[0,1]范围！")
        
        if checked >= 10:
            break
    
    # 4. 模拟TaskAlignedAssigner的输入
    print("\n【步骤4】模拟TaskAlignedAssigner输入...")
    print("  加载模型以获取anchor points...")
    
    model = YOLO('ultralytics/cfg/models/v8/yolov8-EdgeAware.yaml', task='detect')
    
    # 获取stride和生成anchor points
    strides = [8, 16, 32]  # YOLOv8默认stride
    img_size = 640
    anchor_points_list = []
    
    for stride in strides:
        h, w = img_size // stride, img_size // stride
        grid_y, grid_x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
        anchor_points = torch.stack([grid_x, grid_y], dim=-1).reshape(-1, 2).float()
        anchor_points = (anchor_points + 0.5) * stride  # 转换到原图坐标
        anchor_points_list.append(anchor_points)
    
    all_anchor_points = torch.cat(anchor_points_list, dim=0)  # [8400, 2]
    print(f"  ✓ 总anchor points数量: {len(all_anchor_points)}")
    print(f"  ✓ Anchor points范围: x∈[{all_anchor_points[:, 0].min():.1f}, {all_anchor_points[:, 0].max():.1f}], "
          f"y∈[{all_anchor_points[:, 1].min():.1f}, {all_anchor_points[:, 1].max():.1f}]")
    
    # 5. 检查GT bbox与anchor points的匹配
    print("\n【步骤5】检查GT bbox与anchor points的匹配（关键！）...")
    
    for i in range(min(5, len(dataset))):
        sample = dataset[i]
        labels = sample.get('cls', None)
        bboxes = sample.get('bboxes', None)  # 应该是归一化的xywh
        
        if labels is None or len(labels) == 0:
            continue
        
        print(f"\n  样本 {i} (共{len(labels)}个目标):")
        
        # 将归一化xywh转为xyxy（绝对坐标）
        bboxes_scaled = bboxes.clone()
        bboxes_scaled[:, [0, 2]] *= img_size  # x, w
        bboxes_scaled[:, [1, 3]] *= img_size  # y, h
        
        # 转为xyxy格式 (x_center, y_center, w, h) -> (x1, y1, x2, y2)
        bboxes_xyxy = torch.zeros_like(bboxes_scaled)
        bboxes_xyxy[:, 0] = bboxes_scaled[:, 0] - bboxes_scaled[:, 2] / 2  # x1
        bboxes_xyxy[:, 1] = bboxes_scaled[:, 1] - bboxes_scaled[:, 3] / 2  # y1
        bboxes_xyxy[:, 2] = bboxes_scaled[:, 0] + bboxes_scaled[:, 2] / 2  # x2
        bboxes_xyxy[:, 3] = bboxes_scaled[:, 1] + bboxes_scaled[:, 3] / 2  # y2
        
        print(f"    GT bbox (xyxy绝对坐标):")
        for j, bbox in enumerate(bboxes_xyxy[:3]):  # 只显示前3个
            print(f"      目标{j}: [{bbox[0]:.1f}, {bbox[1]:.1f}, {bbox[2]:.1f}, {bbox[3]:.1f}]")
        
        # 检查有多少anchor points在GT bbox内
        for j, bbox_xyxy in enumerate(bboxes_xyxy[:3]):
            x1, y1, x2, y2 = bbox_xyxy
            
            # 计算anchor points到bbox边界的距离
            lt = all_anchor_points - bbox_xyxy[:2]  # [N, 2] - [x1, y1]
            rb = bbox_xyxy[2:] - all_anchor_points  # [x2, y2] - [N, 2]
            bbox_deltas = torch.cat([lt, rb], dim=1)  # [N, 4]
            
            # 如果所有4个距离都>0，则anchor在bbox内
            inside_mask = bbox_deltas.min(dim=1)[0] > 0
            num_inside = inside_mask.sum().item()
            
            bbox_area = (x2 - x1) * (y2 - y1)
            
            print(f"      目标{j}: {num_inside} 个anchor points在bbox内 (bbox面积={bbox_area:.1f})")
            
            if num_inside == 0:
                print(f"        ❌ 警告：没有anchor points在此bbox内！这会导致无法分配正样本！")
                print(f"        bbox尺寸: w={x2-x1:.1f}, h={y2-y1:.1f}")
                
                # 找到最近的anchor point
                distances = torch.norm(all_anchor_points - torch.tensor([[(x1+x2)/2, (y1+y2)/2]]), dim=1)
                nearest_idx = distances.argmin()
                nearest_point = all_anchor_points[nearest_idx]
                print(f"        最近的anchor: [{nearest_point[0]:.1f}, {nearest_point[1]:.1f}], 距离={distances[nearest_idx]:.1f}")
    
    # 6. 总结建议
    print("\n" + "="*80)
    print("📊 诊断总结")
    print("="*80)
    print("如果看到'没有anchor points在bbox内'，可能原因：")
    print("  1. bbox过小：目标尺寸太小，落在两个anchor points之间")
    print("  2. bbox格式错误：xywh↔xyxy转换错误")
    print("  3. anchor stride太大：8/16/32像素对于小目标不够密集")
    print("\n建议修复方案：")
    print("  ✓ 方案1：增加anchor密度（添加stride=4的层）")
    print("  ✓ 方案2：调整TaskAlignedAssigner的center_radius（扩大正样本候选区域）")
    print("  ✓ 方案3：检查数据增强是否过度缩小了目标")
    print("="*80)

if __name__ == '__main__':
    try:
        diagnose_data_and_assignment()
    except Exception as e:
        print(f"\n❌ 诊断过程出错：{e}")
        import traceback
        traceback.print_exc()

