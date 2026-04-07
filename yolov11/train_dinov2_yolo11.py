"""
DINOv2-ViT-S/14 + YOLO11 目标检测训练脚本

使用 Meta DINOv2 作为骨干（冻结权重），接标准 YOLO11 PAN-FPN + Detect Head。
通过 YAML 配置文件 yolo11-dinov2.yaml 驱动，完全兼容 Ultralytics YOLO trainer。

注意事项:
  - 首次运行会从 torch.hub 下载 DINOv2 预训练权重 (~85MB)
  - 若服务器无网络，请先保存权重后填写 LOCAL_DINOV2_WEIGHTS 路径（见下方）
  - 输入分辨率推荐 630 (=45×14)，避免 patch 边界对齐误差
  - DINOv2 权重默认冻结，只训练适配卷积 + YOLO Neck + Detect Head
  - 建议 batch=8（ViT 显存占用较大）

离线使用（服务器无网络时）:
  1. 在有网机器执行:
       python -c "import torch; m=torch.hub.load('facebookresearch/dinov2','dinov2_vits14'); torch.save(m.state_dict(),'dinov2_vits14.pth')"
  2. 把 dinov2_vits14.pth 传到服务器
  3. 修改下方 LOCAL_DINOV2_WEIGHTS 为服务器上的完整路径

使用方法:
    python train_dinov2_yolo11.py           # 开始训练
    python train_dinov2_yolo11.py --resume  # 断点续训
    python train_dinov2_yolo11.py --verify  # 只验证模型结构
"""

# ★ 离线权重路径（留空 = torch.hub 在线下载，填路径 = 本地加载）
LOCAL_DINOV2_WEIGHTS = ""
# LOCAL_DINOV2_WEIGHTS = "/root/autodl-tmp/dinov2_vits14.pth"

import sys
import os
import argparse

# ======= 路径配置 =======
_SCRIPT_DIR       = os.path.dirname(os.path.abspath(__file__))
_ULTRALYTICS_PATH = os.path.join(_SCRIPT_DIR, "ultralytics-main")
if _ULTRALYTICS_PATH not in sys.path:
    sys.path.insert(0, _ULTRALYTICS_PATH)

from ultralytics import YOLO
from ultralytics.utils import LOGGER


def verify_model():
    """验证模型能否正常构建和前向推断"""
    import torch

    LOGGER.info("=" * 60)
    LOGGER.info("DINOv2-ViT-S/14 + YOLO11 模型验证")
    LOGGER.info("注意: 需要从 torch.hub 下载 DINOv2 权重")
    LOGGER.info("=" * 60)

    yaml_path = os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11",
        "yolo11-dinov2.yaml"
    )
    model = YOLO(yaml_path)

    total     = sum(p.numel() for p in model.model.parameters()) / 1e6
    trainable = sum(p.numel() for p in model.model.parameters() if p.requires_grad) / 1e6
    LOGGER.info(f"总参数量:    {total:.2f}M")
    LOGGER.info(f"可训练参数:  {trainable:.2f}M  (DINOv2 ViT 冻结)")

    # 前向推断验证 (630=45×14 完美对齐 DINOv2 patch_size)
    model.model.eval()
    dummy = torch.randn(1, 3, 630, 630)
    with torch.no_grad():
        out = model.model(dummy)

    if isinstance(out, (tuple, list)):
        first = out[0]
        if hasattr(first, "shape"):
            LOGGER.info(f"预测输出 shape: {first.shape}")
        else:
            LOGGER.info(f"输出类型: {type(out)}, 元素数: {len(out)}")
    LOGGER.info("模型验证通过！")
    LOGGER.info("=" * 60)


def _setup_differential_lr(trainer):
    """
    端到端微调差分学习率：DINOv2 ViT 参数使用全局 lr 的 1/10，
    保护预训练特征不被过快破坏，同时允许 Neck+Head 正常收敛。

    必须同时修改 pg['lr'] 和 pg['initial_lr']，
    确保 Ultralytics 的 cosine lr_scheduler 全程保持差分比例。
    """
    backbone_scale = 0.1
    dino_param_ids = {
        id(p) for n, p in trainer.model.named_parameters()
        if "model.0.dino." in n
    }
    modified = 0
    for pg in trainer.optimizer.param_groups:
        params = pg.get("params", [])
        if not params:
            continue
        if any(id(p) in dino_param_ids for p in params):
            pg["lr"] *= backbone_scale
            if "initial_lr" in pg:
                pg["initial_lr"] *= backbone_scale
            modified += 1
    LOGGER.info(
        f"[差分学习率] {modified} 个 DINOv2 参数组 lr 缩至 "
        f"1/{int(1/backbone_scale)}  "
        f"（DINOv2: {trainer.args.lr0 * backbone_scale:.2e}  "
        f"Neck/Head: {trainer.args.lr0:.2e}）"
    )


def _patch_yaml_local_weights(yaml_path, local_weights):
    """
    若 LOCAL_DINOV2_WEIGHTS 非空，动态将 YAML 里的空路径替换为本地路径，
    写入临时文件，供 YOLO() 使用，训练结束后自动清除。
    """
    import tempfile, shutil
    if not local_weights:
        return yaml_path, None  # 不需要替换
    with open(yaml_path, "r", encoding="utf-8") as f:
        content = f.read()
    # 将单参数列表替换为含本地路径的双参数列表
    patched = content.replace(
        '["dinov2_vits14"]',
        f'["dinov2_vits14", "{local_weights}"]',
    )
    tmp = tempfile.NamedTemporaryFile(
        mode="w", suffix=".yaml", delete=False, encoding="utf-8"
    )
    tmp.write(patched)
    tmp.close()
    LOGGER.info(f"[DINOv2] 已将本地权重路径注入临时 YAML: {tmp.name}")
    return tmp.name, tmp.name   # (使用路径, 待删除路径)


def train(args):
    data_yaml = os.path.join(_SCRIPT_DIR, "safe.yaml")   # nc=7，已更新
    yaml_path  = os.path.join(
        _ULTRALYTICS_PATH, "ultralytics", "cfg", "models", "11",
        "yolo11-dinov2.yaml"
    )
    save_dir = os.path.join(_SCRIPT_DIR, "runs", "detect")

    # 如果设置了本地权重，动态注入 YAML
    use_yaml, tmp_yaml = _patch_yaml_local_weights(yaml_path, LOCAL_DINOV2_WEIGHTS)

    if args.resume:
        last_pt = os.path.join(save_dir, "dinov2-vits14-yolo11n", "weights", "last.pt")
        if os.path.isfile(last_pt):
            LOGGER.info(f"断点续训: {last_pt}")
            model = YOLO(last_pt)
        else:
            LOGGER.warning(f"未找到断点权重 {last_pt}，从头训练")
            model = YOLO(use_yaml)
    else:
        model = YOLO(use_yaml)

    # 清除临时 YAML
    if tmp_yaml and os.path.isfile(tmp_yaml):
        try:
            os.remove(tmp_yaml)
        except OSError:
            pass

    # 差分学习率：DINOv2 backbone 已冻结（requires_grad=False），
    # _setup_differential_lr 仅在解冻场景下有效，此处保留备用
    model.add_callback("on_train_start", _setup_differential_lr)

    LOGGER.info(f"数据集:  {data_yaml}")
    LOGGER.info(f"骨干:    DINOv2-ViT-S/14  权重={'本地:' + LOCAL_DINOV2_WEIGHTS if LOCAL_DINOV2_WEIGHTS else 'torch.hub'}")

    results = model.train(
        data=data_yaml,
        epochs=200,
        imgsz=630,        # 630=45×14，DINOv2 patch_size=14 完美对齐
        batch=8,          # ViT 显存占用大，4090D(24GB) 跑 batch=8 稳定
        device=0,
        workers=4,
        project=save_dir,
        name="dinov2-vits14-yolo11n",
        patience=50,

        # ── 学习率 ───────────────────────────────────────────────────────
        # 【修复 LR 突刺说明】
        #   原问题：warmup 结束时 LR 从 9.5e-05 骤升至 9.4e-04（10x），
        #           导致 epoch 12 训练损失翻倍，mAP 从 3.2% 崩至 0.15%。
        #   修复：降低 lr0，同时把 warmup_bias_lr 设为 lr0 的 10%，
        #         使 warmup 结束后的 LR 平滑过渡，不出现突刺。
        optimizer       = "AdamW",
        lr0             = 0.0005,       # 降至 0.0005（原 0.001），减小突刺幅度
        lrf             = 0.01,         # 最终 lr = 0.0005×0.01 = 5e-6
        cos_lr          = True,         # cosine 衰减
        warmup_epochs   = 3,            # 标准 3 epoch warmup（原 10，减少突刺窗口）
        warmup_bias_lr  = 0.00005,      # = lr0×0.1，warmup 结束时与主 lr 自然衔接
        momentum        = 0.9,          # AdamW 中作为 beta1
        weight_decay    = 5e-4,

        # ── 数据增强 ─────────────────────────────────────────────────────
        mosaic          = 1.0,
        mixup           = 0.1,
        copy_paste      = 0.0,
        close_mosaic    = 20,
        fliplr          = 0.5,
        hsv_h           = 0.015,
        hsv_s           = 0.7,
        hsv_v           = 0.4,

        # ── 保存 / 验证 ──────────────────────────────────────────────────
        save            = True,
        save_period     = 10,
        val             = True,
        amp             = True,
        cache           = False,
        resume          = args.resume,
        exist_ok        = True,
        verbose         = True,
        plots           = True,
        seed            = 0,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="DINOv2-ViT-S/14 + YOLO11 训练")
    parser.add_argument("--resume", action="store_true", help="从断点续训")
    parser.add_argument("--verify", action="store_true", help="只验证模型，不训练")
    args = parser.parse_args()

    if args.verify:
        verify_model()
    else:
        train(args)


if __name__ == "__main__":
    main()
