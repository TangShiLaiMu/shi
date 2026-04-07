# YOLOv5模型构建时的参数传递示例

def parse_model(d, ch):  # YOLOv5的模型解析函数
    """
    d: YAML配置字典
    ch: 输入通道数列表
    """
    # 1. 读取全局参数
    nc = d['nc']            # 80 (类别数)
    ft_coef = d['ft_coef']  # 10 (傅里叶系数项数)
    lamda = d['lamda']      # 1.0 (损失权重)
    d0 = d['d0']           # 2.0 (归一化参数)
    anchors = d['anchors']  # anchor配置
    
    # 2. 解析head部分
    for i, (f, n, m, args) in enumerate(d['head']):
        if m == 'FTInfer':
            # 3. 替换参数占位符为实际值
            args = [ft_coef, lamda, d0, anchors]
            
            # 4. 实例化FTInfer模块
            # 注意：需要根据之前的修改调整参数
            if m == 'FTInfer':
                # 原有anchor版本 (修改前)
                # args = [ft_coef, lamda, d0, anchors, ch, stride]
                
                # 无anchor版本 (修改后)
                args = [ft_coef, lamda, d0, nl=3, ch=ch[f], stride=[8,16,32]]
            
            # 5. 创建模块实例
            module = FTInfer(*args)
            
    return model

# 实际调用示例
config = {
    'ft_coef': 10,    # 每个目标输出10组傅里叶系数
    'lamda': 1.0,     # 损失函数权重
    'd0': 2.0,        # 归一化参数
    'anchors': [...], # anchor配置
    'head': [
        # ...其他层...
        [[27, 30, 33], 1, 'FTInfer', ['ft_coef', 'lamda', 'd0', 'anchors']]
    ]
}
