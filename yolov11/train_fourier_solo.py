"""
YOLO11n + EdgeFusion + FTInferSolo（单头）训练脚本

架构：双头（Detect + FTInfer）→ 单头（FTInferSolo）
  - FTInferSolo 同时负责 bbox 检测（DFL）+ 分类 + Fourier 轮廓预测
  - SEGate 通道注意力只作用于 Fourier 分支（检测分支保持原始特征）
  - 梯度无冲突，训练更稳定

使用方法：
    cd /root/autodl-tmp/ultralytics-main

    # 从头训练（随机初始化）
    python yolov11/train_fourier_solo.py

    # 从 v5 双头权重迁移（精度对比实验）
    python yolov11/train_fourier_solo.py \\
        --pretrain yolov11/runs/detect/yolo11n-edge-fourier-v5b/weights/best.pt

    # 断点续训
    python yolov11/train_fourier_solo.py --resume
"""

import sys
import os
import argparse

_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
_ULTRALYTICS_PATH = os.path.join(_SCRIPT_DIR, "ultralytics-main")
if _ULTRALYTICS_PATH not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_PATH)

from ultralytics import YOLO


def find_last_pt(name=None, base="detect"):
    runs_dir = os.path.join(_SCRIPT_DIR, "runs", base)
    if not os.path.isdir(runs_dir):
        return None
    candidates = []
    search_dirs = [name] if name else os.listdir(runs_dir)
    for d in search_dirs:
        pt = os.path.join(runs_dir, d, "weights", "last.pt")
        if os.path.isfile(pt):
            candidates.append(pt)
    return max(candidates, key=os.path.getmtime) if candidates else None


def main():
    parser = argparse.ArgumentParser(description="YOLO11n FTInferSolo 单头训练")
    parser.add_argument("--resume",   action="store_true")
    parser.add_argument("--ckpt",     type=str, default=None)
    parser.add_argument("--name",     type=str, default=None)
    parser.add_argument("--pretrain", type=str, default=None)
    args = parser.parse_args()

    data_yaml  = os.path.join(_SCRIPT_DIR, "safe.yaml")
    yaml_path  = os.path.join(
        _ULTRALYTICS_PATH,
        "ultralytics", "cfg", "models", "11", "yolo11n-Fourier-solo.yaml"
    )
    train_name = args.name or "yolo11n-fourier-solo-v1"

    # ── 加载模型 ──────────────────────────────────────────────────────────
    do_resume = False
    if args.resume:
        last_pt = args.ckpt or find_last_pt(args.name, "detect")
        if last_pt and os.path.isfile(last_pt):
            print(f"✅ 断点续训: {last_pt}")
            model     = YOLO(last_pt)
            do_resume = True
            if args.name is None:
                train_name = os.path.basename(os.path.dirname(os.path.dirname(last_pt)))
        else:
            print("⚠️  未找到 last.pt，改为全新训练")
            model = YOLO(yaml_path)
    else:
        print(f"🚀 从 YAML 构建 FTInferSolo 模型: {yaml_path}")
        model = YOLO(yaml_path)

    # ── --pretrain 迁移学习回调 ─────────────────────────────────────────
    if args.pretrain and not do_resume:
        import torch

        _pt = args.pretrain
        if not os.path.isabs(_pt):
            _pt_cand = os.path.join(_SCRIPT_DIR, _pt)
            if os.path.isfile(_pt_cand):
                _pt = _pt_cand

        if os.path.isfile(_pt):
            print(f"📦 迁移学习注册: {_pt}")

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
                return {}

            _src_state = _extract_state(_pt)
            _pretrain_pt = _pt

            def _load_pretrain_cb(trainer):
                if not _src_state:
                    print("⚠️  [pretrain] state_dict 为空，跳过")
                    return
                tgt   = trainer.model.state_dict()
                match = {k: v for k, v in _src_state.items()
                         if k in tgt and tgt[k].shape == v.shape}
                skip  = [k for k in _src_state if k not in match]
                news  = [k for k in tgt if k not in _src_state]
                tgt.update(match)
                trainer.model.load_state_dict(tgt, strict=False)
                print(f"\n✅ [pretrain] 权重注入完成: {len(match)}/{len(_src_state)} 参数组")
                print(f"   跳过: {len(skip)}  |  新增层: {len(news)}")

            model.add_callback("on_pretrain_routine_end", _load_pretrain_cb)
        else:
            print(f"⚠️  --pretrain 路径不存在: {_pt}")

    print(f"数据集: {data_yaml}")

    # ── FTInferSolo 权重确认 ──────────────────────────────────────────────
    # 权重已在 FTInferSolo.__init__ 中设置为 ft_xy=4.0, ft_coef=12.0
    # 这里只打印，确认 model.model 已构建完毕
    for m in model.model.model:
        if m.__class__.__name__ == "FTInferSolo":
            print(f"[FTInferSolo] ft_xy_weight={m.ft_xy_weight}, "
                  f"ft_coef_weight={m.ft_coef_weight}, use_router={m.use_router}, "
                  f"nc={m.nc}, ft_coef={m.ft_coef}")

    # ── 训练 ──────────────────────────────────────────────────────────────
    model.train(
        data    = data_yaml,
        imgsz   = 640,
        epochs  = 250,
        batch   = 16,
        workers = 4,
        device  = "0",

        project  = os.path.join(_SCRIPT_DIR, "runs", "detect"),
        name     = train_name,
        resume   = do_resume,

        patience     = 50,
        save         = True,
        save_period  = 10,

        # 与双头版完全相同的优化器参数（便于公平对比）
        optimizer       = "SGD",
        cos_lr          = True,
        lr0             = 0.001,
        lrf             = 0.01,
        momentum        = 0.937,
        weight_decay    = 0.0005,
        warmup_epochs   = 0.0,
        warmup_momentum = 0.8,
        warmup_bias_lr  = 0.0,
        nbs             = 64,

        box = 7.5,
        cls = 0.5,
        dfl = 1.5,

        mosaic          = 1.0,
        mixup           = 0.2,
        copy_paste      = 0.1,
        translate       = 0.1,
        scale           = 0.5,
        degrees         = 0.0,
        shear           = 0.0,
        perspective     = 0.0,
        flipud          = 0.0,
        fliplr          = 0.5,
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.4,
        erasing         = 0.4,
        close_mosaic    = 20,

        label_smoothing = 0.0,
        dropout         = 0.0,

        val             = True,
        iou             = 0.7,
        conf            = 0.001,
        max_det         = 300,

        amp             = True,
        fraction        = 1.0,
        verbose         = True,
        plots           = True,
        seed            = 0,
        cache           = False,
        exist_ok        = True,
    )


if __name__ == "__main__":
    main()
