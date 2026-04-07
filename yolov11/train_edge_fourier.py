"""
YOLO11n + 边缘增强（EdgeFusion）+ 傅里叶轮廓（FTInfer）训练脚本

数据集要求（启用傅里叶训练）：
    safe.yaml 中设置 ft_coef: 4
    数据集目录下需要有 ft_labels/ 子目录，存放同名 .ft 文件
    例如：images/xxx.jpg → ft_labels/xxx.ft

使用方法：
    python train_edge_fourier.py                              # v5 全新训练（na=1 + SEGate）
    python train_edge_fourier.py --resume                     # 断点续训：自动寻找 last.pt
    python train_edge_fourier.py --resume --name v5           # 指定实验名续训
    python train_edge_fourier.py --resume --ckpt /path/last.pt# 指定权重路径续训
    python train_edge_fourier.py --pretrain /path/best.pt     # 从 v4 best.pt 迁移学习（架构变更时用）
"""

import sys
import os
import argparse

_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
_ULTRALYTICS_PATH = os.path.join(_SCRIPT_DIR, "ultralytics-main")
if _ULTRALYTICS_PATH not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_PATH)

from ultralytics import YOLO


def find_last_pt(name=None):
    """在 runs/train/ 下自动寻找最新的 last.pt。

    搜索顺序：
      1. 指定 --name 时，只查该目录
      2. 未指定时，遍历所有实验目录，返回最近修改的 last.pt
    """
    runs_dir = os.path.join(_SCRIPT_DIR, "runs", "train")
    if not os.path.isdir(runs_dir):
        return None

    candidates = []
    search_dirs = [name] if name else os.listdir(runs_dir)
    for d in search_dirs:
        pt = os.path.join(runs_dir, d, "weights", "last.pt")
        if os.path.isfile(pt):
            candidates.append(pt)

    if not candidates:
        return None
    # 返回最近修改的
    return max(candidates, key=os.path.getmtime)


def main():
    parser = argparse.ArgumentParser(description="YOLO11 Edge+Fourier 训练（支持 n/s 档）")
    parser.add_argument("--resume", action="store_true",
                        help="断点续训：自动寻找或指定 last.pt 继续训练")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="指定断点权重路径（与 --resume 配合使用）")
    parser.add_argument("--name", type=str, default=None,
                        help="实验名称（也用于定位 last.pt）")
    parser.add_argument("--pretrain", type=str, default=None,
                        help="迁移学习：从指定 .pt 加载匹配的权重（strict=False），"
                             "如 --pretrain yolo11s.pt 加载官方 COCO 预训练 backbone")
    parser.add_argument("--data", type=str, default=None,
                        help="数据集 YAML 路径（默认使用 safe.yaml）；"
                             "切换数据集时用，如 --data safe_calibration.yaml")
    parser.add_argument("--scale", type=str, default="s", choices=["n", "s"],
                        help="模型档位：n=nano(~3.5M), s=small(~12M，默认)。"
                             "n 用于快速验证，s 用于正式训练突破性能瓶颈")
    args = parser.parse_args()

    # ===== 路径配置 =====
    if args.data:
        data_yaml = args.data if os.path.isabs(args.data) else os.path.join(_SCRIPT_DIR, args.data)
    else:
        data_yaml = os.path.join(_SCRIPT_DIR, "safe.yaml")

    # 根据 --scale 选择 YAML 和默认实验名
    _yaml_name = f"yolo11{args.scale}-Edge-Fourier.yaml"
    yaml_path  = os.path.join(
        _ULTRALYTICS_PATH,
        "ultralytics", "cfg", "models", "11", _yaml_name
    )
    _default_name = "yolo11s-edge-fourier-v7" if args.scale == "s" else "yolo11n-edge-fourier-v6"
    train_name = args.name or _default_name
    print(f"📐 模型档位: {args.scale.upper()}  →  {_yaml_name}  →  实验名: {train_name}")

    # ===== 加载模型 =====
    do_resume = False   # 是否把 resume=True 传给 model.train()

    if args.resume:
        # 优先使用 --ckpt 指定路径
        last_pt = args.ckpt or find_last_pt(args.name)
        if last_pt and os.path.isfile(last_pt):
            print(f"✅ 断点续训，加载权重: {last_pt}")
            model     = YOLO(last_pt)
            do_resume = True
            # 实验名与上次保持一致，才能真正续接进度
            if args.name is None:
                # 从路径反推实验名  .../runs/train/<name>/weights/last.pt
                train_name = os.path.basename(
                    os.path.dirname(os.path.dirname(last_pt))
                )
                print(f"   实验名自动设为: {train_name}")
        else:
            print(f"⚠️  --resume 已指定但未找到 last.pt，改为全新训练")
            model = YOLO(yaml_path)
    else:
        # 全新训练（或 --pretrain 迁移学习）
        print(f"🚀 从 YAML 构建 v5 模型 (na=1 anchor-free + SEGate): {yaml_path}")
        model = YOLO(yaml_path)

    # ===== --pretrain：通过回调在 Trainer 重建模型后加载权重 ======================
    # 关键：Ultralytics model.train() 内部会用 YAML 重新构建模型（get_model），
    #       直接在 model.model 上加载的权重会被丢弃。
    #       正确做法：注册 on_pretrain_routine_end 回调，在 Trainer 构建完模型后注入权重。
    if args.pretrain and not do_resume:
        import torch, os as _os

        # 解析路径：优先绝对路径，其次相对于脚本目录
        _pt = args.pretrain
        if not _os.path.isabs(_pt):
            _pt_candidate = _os.path.join(_SCRIPT_DIR, _pt)
            if _os.path.isfile(_pt_candidate):
                _pt = _pt_candidate

        if _os.path.isfile(_pt):
            print(f"\n📦 迁移学习注册：将在 Trainer 构建完成后从以下路径加载权重：\n   {_pt}")

            # ── 提取 state_dict ──────────────────────────────────────────────
            def _extract_state(pt_path):
                ckpt = torch.load(pt_path, map_location="cpu")
                for key in ("model", "ema"):
                    cand = ckpt.get(key) if isinstance(ckpt, dict) else None
                    if cand is None:
                        continue
                    if hasattr(cand, "state_dict"):
                        return cand.state_dict()
                    if isinstance(cand, dict) and cand and isinstance(
                        next(iter(cand.values())), torch.Tensor
                    ):
                        return cand
                if hasattr(ckpt, "state_dict"):
                    return ckpt.state_dict()
                if isinstance(ckpt, dict) and ckpt and isinstance(
                    next(iter(ckpt.values())), torch.Tensor
                ):
                    return ckpt
                return {}

            _src_state = _extract_state(_pt)
            _pretrain_pt = _pt   # 供回调打印

            # ── 回调：Trainer 构建完模型后执行 ───────────────────────────────
            def _load_pretrain_cb(trainer):
                if not _src_state:
                    print("⚠️  [pretrain callback] state_dict 为空，跳过")
                    return
                tgt   = trainer.model.state_dict()
                match = {k: v for k, v in _src_state.items()
                         if k in tgt and tgt[k].shape == v.shape}
                skip  = [k for k in _src_state if k not in match]
                news  = [k for k in tgt if k not in _src_state]
                tgt.update(match)
                trainer.model.load_state_dict(tgt, strict=False)
                print(f"\n✅ [pretrain callback] 权重注入完成（Trainer 重建模型后）")
                print(f"   来源: {_pretrain_pt}")
                print(f"   加载匹配: {len(match)} / {len(_src_state)} 个参数组")
                print(f"   跳过（形状不符）: {len(skip)} 个")
                print(f"   新增层（随机初始化）: {len(news)} 个")
                if news:
                    for k in news[:6]:
                        print(f"      {k}")
                    if len(news) > 6:
                        print(f"      ... 共 {len(news)} 个")
                # 确认 FTInfer 权重（model.train() 重建后，默认值应已生效）
                for m in trainer.model.model:
                    if m.__class__.__name__ == "FTInfer":
                        print(f"   [FTInfer] ft_xy_weight={m.ft_xy_weight}, "
                              f"ft_coef_weight={m.ft_coef_weight}, use_router={m.use_router}")

            # 注册到 on_pretrain_routine_end：Trainer 完成模型构建、移至 GPU 之后，
            # 训练循环开始之前触发，保证权重注入时机正确。
            model.add_callback("on_pretrain_routine_end", _load_pretrain_cb)

        else:
            print(f"⚠️  --pretrain 路径不存在，跳过预加载")
            print(f"   尝试的路径: {args.pretrain}")
            print(f"   脚本目录:   {_SCRIPT_DIR}")
            print(f"   请使用绝对路径，例如：")
            print(f"   --pretrain /root/autodl-tmp/ultralytics-main/yolov11/runs/train/"
                  f"yolo11n-edge-fourier-v4/weights/best.pt")

    print(f"数据集配置: {data_yaml}")

    # ===== FTInfer 训练参数说明 =====
    # ft_xy_weight=4.0, ft_coef_weight=12.0 已在 Filter.py FTInfer.__init__ 中设为默认值，
    # model.train() 内部重建模型时自动生效，无需在此重复设置。
    # （旧版在此设置会被 model.train() 重建模型覆盖掉，属于无效操作）
    #
    # 若需要查看当前值，可在 on_pretrain_routine_end 回调中打印：
    if not args.pretrain and not do_resume:
        def _check_ftinfer_params(trainer):
            for m in trainer.model.model:
                if m.__class__.__name__ == "FTInfer":
                    print(f"[FTInfer 构建后] ft_xy_weight={m.ft_xy_weight}, "
                          f"ft_coef_weight={m.ft_coef_weight}, use_router={m.use_router}, na={m.na}")
        model.add_callback("on_pretrain_routine_end", _check_ftinfer_params)

    # ===== MSDNet风格边界复杂度路由器：打印路由结构 =====
    try:
        from ultralytics.nn.modules.network.tree_router import BoundaryComplexityRouter
        _router = BoundaryComplexityRouter(threshold=0.25, simple_coef=2, complex_coef=4)
        _router.print_tree()
    except Exception:
        pass

    # ===== 档位自适应参数 =====
    # s 档比 n 档宽 2 倍，显存约 2.5x，需要减小 batch；收敛更稳，epochs 可多训
    _is_s = (args.scale == "s")
    _batch   = 8  if _is_s else 16   # s: 4090D(24GB) 下 batch=8 安全；n: batch=16
    _epochs  = 300 if _is_s else 250  # s 档参数更多，给更多时间收敛

    # ===== 训练 =====
    model.train(
        data    = data_yaml,
        imgsz   = 640,
        epochs  = _epochs,
        batch   = _batch,
        workers = 4,
        device  = "0",

        project  = os.path.join(_SCRIPT_DIR, "runs", "train"),
        name     = train_name,
        resume   = do_resume,   # True=完全续接（epoch/optimizer/lr 全部恢复）

        # ── 早停 ─────────────────────────────────────────────────────
        patience    = 50,

        # ── 检查点保存 ───────────────────────────────────────────────
        save         = True,
        save_period  = 10,

        # ── 优化器 ──────────────────────────────────────────────────
        # 【策略说明 v7】
        #   从 n 档(v6) 经验：0.837 是 nano 容量天花板
        #   s 档宽度 2×，参数 ~3.4×，backbone 表达力更强
        #   同样使用 yolo11s.pt 预训练 backbone（--pretrain yolo11s.pt）
        #   Fourier 延迟启动（fourier_start_epoch=50）同 v6
        #   resume=True 续训：lr 由 checkpoint 自动恢复，以下值被忽略
        optimizer       = "SGD",
        cos_lr          = True,
        lr0             = 0.01,       # YOLO 官方全新训练标准值（s 档同 n 档）
        lrf             = 0.01,       # 最终 LR = 0.01 × 0.01 = 0.0001
        momentum        = 0.937,
        weight_decay    = 0.0005,
        warmup_epochs   = 3.0,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.1,
        nbs             = 64,

        # ── 损失权重 ─────────────────────────────────────────────────
        box = 7.5,
        cls = 0.5,
        dfl = 1.5,

        # ── 数据增强 ─────────────────────────────────────────────────
        mosaic          = 1.0,        # Mosaic 拼接（训练前期）
        mixup           = 0.2,        # MixUp 混合（提高至0.2增强边界类别鲁棒性）
        copy_paste      = 0.1,        # 复制粘贴（提升小目标召回率）
        translate       = 0.1,        # 随机平移 ±10%
        scale           = 0.5,        # 随机缩放 ±50%
        degrees         = 0.0,        # 禁用旋转（保护傅里叶系数方向一致性）
        shear           = 0.0,        # 禁用错切（同上）
        perspective     = 0.0,        # 透视变换（微弱形变建议关闭）
        flipud          = 0.0,        # 垂直翻转（PPE 竖向标注，关闭）
        fliplr          = 0.5,        # 水平翻转 50%
        hsv_h           = 0.015,      # 色相抖动
        hsv_s           = 0.7,        # 饱和度抖动
        hsv_v           = 0.4,        # 明度抖动
        erasing         = 0.4,        # 随机擦除（遮挡模拟）
        close_mosaic    = 20,         # 最后 20 epoch 关闭 Mosaic（给更长稳定期）

        # ── 正则化 ───────────────────────────────────────────────────
        label_smoothing = 0.0,        # 标签平滑（目标检测通常不用）
        dropout         = 0.0,        # Dropout（轻量模型不建议开）

        # ── 验证 / 推理 ──────────────────────────────────────────────
        val             = True,
        iou             = 0.7,        # NMS IoU 阈值（COCO 标准）
        conf            = 0.001,      # 验证时置信度阈值（低阈值保证 recall 完整）
        max_det         = 300,        # 单图最大检测框数

        # ── 精度 / 速度 ──────────────────────────────────────────────
        amp             = True,       # 混合精度（加速 + 节省显存）
        fraction        = 1.0,        # 使用全量训练集（0~1 可调）

        # ── 日志 / 可视化 ────────────────────────────────────────────
        verbose         = True,
        plots           = True,       # 保存训练曲线、混淆矩阵等
        seed            = 0,          # 固定随机种子，保证可复现
        cache           = False,      # 不缓存图片到内存（大数据集省内存）
        exist_ok        = True,       # 允许覆盖同名实验目录
    )


if __name__ == "__main__":
    main()
