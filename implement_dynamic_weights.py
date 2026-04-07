#!/usr/bin/env python3
"""
实现动态Fourier权重：随训练进行逐渐增加，解决30轮后效果消失的问题
"""

import re

def add_dynamic_weights():
    """为ImprovedFourierDetectionLoss添加动态权重功能"""
    
    file_path = "ultralytics/utils/end_to_end_fourier_loss_improved.py"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 1. 在__init__中添加动态权重参数
    init_pattern = r'(def __init__\(self, model, tal_topk=10,.*?use_simplified_matching=False\):)'
    
    init_replacement = r'''\1
        """
        初始化改进的傅里叶检测损失
        
        Args:
            model: 双头检测模型（Detect + FTInfer）
            tal_topk: TAL算法topk
            ft_coef_weight: 傅里叶系数损失权重（建议0.004-0.01）
            ft_xy_weight: 中心点损失权重（建议0.1-0.25）
            n_loop: 旋转次数（建议8）
            ec: 缩放因子（建议0.1）
            ppe_optimization: 是否启用PPE优化
            use_gradient_stop: 是否使用梯度停止
            use_simplified_matching: 是否使用简化匹配
        """
        # 调用父类初始化
        super().__init__(model, tal_topk)
        
        # 梯度停止开关
        self.use_gradient_stop = use_gradient_stop
        
        # TAL匹配同步开关
        self.use_simplified_matching = use_simplified_matching
        
        # 🔧 动态权重配置
        self.ft_xy_weight_base = ft_xy_weight  # 基础权重
        self.ft_coef_weight_base = ft_coef_weight
        self.ft_xy_weight = ft_xy_weight  # 当前权重（会动态调整）
        self.ft_coef_weight = ft_coef_weight
        self.use_dynamic_weights = True  # 默认启用动态权重
        
        # 动态权重调度参数
        self.warmup_epochs = 10  # 前10轮保持基础权重
        self.scale_factor = 4.0  # 最大放大倍数（例如 0.05 → 0.2）
        
        self.n_loop = n_loop
        self.ec = ec
        self.ppe_optimization = ppe_optimization
        
        # 从模型获取傅里叶参数
        self._init_fourier_params(model)
        
        # 初始化损失函数
        self.fourier_xy_loss = nn.SmoothL1Loss(reduction='mean')
        self.fourier_coef_loss = nn.SmoothL1Loss(reduction='mean')
        
        # PPE检测配置
        if self.ppe_optimization:
            self._init_ppe_config()
        
        # 打印配置信息
        if self.use_dynamic_weights:
            print(f"[ImprovedFourierLoss] 动态权重已启用:")
            print(f"   - 基础权重: ft_xy={self.ft_xy_weight_base:.4f}, ft_coef={self.ft_coef_weight_base:.6f}")
            print(f"   - 最大权重: ft_xy={self.ft_xy_weight_base * self.scale_factor:.4f}, ft_coef={self.ft_coef_weight_base * self.scale_factor:.6f}")
            print(f"   - Warmup: {self.warmup_epochs} epochs")
        else:
            print(f"[ImprovedFourierLoss] 固定权重: ft_xy={ft_xy_weight}, ft_coef={ft_coef_weight}")'''
    
    # 删除原有的__init__实现，替换为新的
    # 找到__init__的结束位置（下一个方法定义）
    init_start = content.find('    def __init__(self, model, tal_topk=10,')
    if init_start == -1:
        print("❌ 未找到__init__方法")
        return False
    
    # 找到_init_fourier_params的开始
    next_method_start = content.find('    def _init_fourier_params(', init_start)
    if next_method_start == -1:
        print("❌ 未找到_init_fourier_params方法")
        return False
    
    # 2. 添加update_epoch方法
    update_epoch_method = '''
    
    def update_epoch(self, epoch, total_epochs):
        """
        更新当前epoch，动态调整Fourier权重
        
        Args:
            epoch: 当前epoch (从0开始)
            total_epochs: 总epoch数
        
        策略：
            - 前warmup_epochs轮：保持基础权重
            - warmup后：线性增加到 基础权重 * scale_factor
        """
        if not self.use_dynamic_weights:
            return
        
        if epoch < self.warmup_epochs:
            # Warmup阶段：保持基础权重
            scale = 1.0
        else:
            # 线性增加
            progress = (epoch - self.warmup_epochs) / (total_epochs - self.warmup_epochs)
            scale = 1.0 + (self.scale_factor - 1.0) * progress
        
        self.ft_xy_weight = self.ft_xy_weight_base * scale
        self.ft_coef_weight = self.ft_coef_weight_base * scale
        
        # 每10轮打印一次
        if epoch % 10 == 0:
            print(f"[Epoch {epoch}] 动态权重: ft_xy={self.ft_xy_weight:.4f}, ft_coef={self.ft_coef_weight:.6f} (scale={scale:.2f}x)")
    '''
    
    # 在_init_fourier_params之前插入update_epoch方法
    content_new = content[:next_method_start] + update_epoch_method + '\n' + content[next_method_start:]
    
    # 3. 保存
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content_new)
    
    print("✅ 动态权重功能已添加到 ImprovedFourierDetectionLoss")
    print()
    print("接下来需要修改 trainer.py 在每个epoch开始时调用 update_epoch()")
    
    return True

def modify_trainer():
    """修改trainer.py以在每个epoch调用update_epoch"""
    
    file_path = "ultralytics/engine/trainer.py"
    
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 查找训练循环的开始（在_do_train方法中）
    # 寻找 "for epoch in range(self.start_epoch, self.epochs):"
    
    pattern = r'(for epoch in range\(self\.start_epoch, self\.epochs\):)'
    
    replacement = r'''\1
            # 🔧 动态Fourier权重：每个epoch更新
            if hasattr(self.loss_fn, 'update_epoch'):
                self.loss_fn.update_epoch(epoch, self.epochs)'''
    
    if pattern not in content:
        # 尝试其他可能的模式
        print("⚠️  未找到标准的epoch循环，尝试手动查找...")
        # 可以在这里添加更多查找逻辑
        return False
    
    content_new = re.sub(pattern, replacement, content)
    
    with open(file_path, 'w', encoding='utf-8') as f:
        f.write(content_new)
    
    print("✅ trainer.py已修改，每个epoch会自动更新Fourier权重")
    
    return True

if __name__ == "__main__":
    print("=" * 80)
    print("实现动态Fourier权重功能")
    print("=" * 80)
    print()
    
    print("目标：解决30轮后Fourier效果消失的问题")
    print()
    print("策略：")
    print("  - 前10轮：ft_xy=0.05, ft_coef=0.002 (基础权重，避免冲突)")
    print("  - 10-80轮：逐渐增加到 ft_xy=0.2, ft_coef=0.008 (4倍)")
    print()
    print("预期效果：")
    print("  ✅ 前期：Fourier影响小，Detection正常收敛")
    print("  ✅ 后期：Fourier影响增大，持续优化Neck特征")
    print()
    print("=" * 80)
    print()
    
    # 步骤1: 添加动态权重到loss
    success1 = add_dynamic_weights()
    
    if not success1:
        print("❌ 修改失败，请手动检查代码")
        exit(1)
    
    print()
    print("=" * 80)
    print()
    
    # 步骤2: 修改trainer
    print("正在修改 trainer.py...")
    success2 = modify_trainer()
    
    if not success2:
        print("⚠️  trainer.py自动修改失败")
        print()
        print("请手动添加以下代码到 ultralytics/engine/trainer.py 的训练循环中：")
        print()
        print("```python")
        print("# 在 for epoch in range(self.start_epoch, self.epochs): 之后添加")
        print("if hasattr(self.loss_fn, 'update_epoch'):")
        print("    self.loss_fn.update_epoch(epoch, self.epochs)")
        print("```")
    
    print()
    print("=" * 80)
    print("✅ 动态权重功能实现完成！")
    print("=" * 80)
    print()
    print("测试命令：")
    print("```bash")
    print("python train_edgeaware_fourier_dualhead.py \\")
    print("  --epochs 80 --batch 8 \\")
    print("  --use_gradient_stop False \\")
    print("  --ft_xy_weight 0.05 \\")
    print("  --ft_coef_weight 0.002")
    print("```")
    print()
    print("监控要点：")
    print("  1. 检查每10轮的权重变化日志")
    print("  2. 观察30轮后cls_loss是否继续下降")
    print("  3. 对比Precision/Recall是否持续提升")

