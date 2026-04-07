# 测试计划：禁用EdgeFusion验证基线

## 🎯 测试目标

验证EdgeFusion是否是导致mAP低的根本原因

---

## 📊 测试假设

```
假设：EdgeFusion在Backbone中污染了所有后续层
验证：禁用EdgeFusion，直接返回x

预期结果：
- 如果mAP恢复到0.60+：EdgeFusion是污染源 ✅
- 如果mAP仍然0.16：问题在其他地方（Detect头或损失函数）
```

---

## 🔧 修改内容

### 文件：edge_fusion.py 第20行

```python
# 修改前
ENABLE_EDGE_FUSION = True

# 修改后
ENABLE_EDGE_FUSION = False  # 禁用EdgeFusion测试
```

---

## 🚀 执行测试

```bash
python TRAIN_EDGE_BN_FIXED.py
```

---

## 📊 预期结果

### 场景A：EdgeFusion是污染源（可能性80%）

```
Epoch 1:  mAP ~0.25 (vs 之前0.004)
Epoch 5:  mAP ~0.50 (vs 之前0.06)
Epoch 15: mAP ~0.60+ (vs 之前0.13)
```

**结论**：EdgeFusion确实污染了特征
**下一步**：
1. 移除EdgeFusion模块
2. 或者重新设计EdgeFusion的位置（移到Head）

### 场景B：问题在其他地方（可能性20%）

```
Epoch 15: mAP 仍然 ~0.15
```

**结论**：问题不在EdgeFusion
**下一步**：
1. 检查Detect头实现
2. 检查损失函数
3. 检查YAML配置

---

## 🎯 测试已启动

EdgeFusion已禁用，请运行训练脚本观察结果！

预期15-20分钟后能看到Epoch 5的mAP。
