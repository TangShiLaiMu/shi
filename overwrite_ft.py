#!/usr/bin/env python3
"""
将数据集根目录下（排除 train/valid labels）收集到的 .ft 按文件名覆盖到
train/labels 与 valid/labels（仅当对应 .txt 存在时写入）。

train / valid 路径为固定常量，不依赖 dataset_root。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple


# 固定目标目录（与 dataset_root 无关）
TRAIN_LABELS_DIR = Path("/root/autodl-tmp/calibration_dataset/train/labels")
VALID_LABELS_DIR = Path("/root/autodl-tmp/calibration_dataset/valid/labels")


def build_source_map(src_root: Path, skip_dirs: List[Path]) -> Dict[str, Path]:
    """递归扫描 src_root 下所有 .ft，按文件名索引；跳过 skip_dirs 及其子路径。"""
    skip_resolved = [d.resolve() for d in skip_dirs if d.exists()]

    def under_skip(p: Path) -> bool:
        try:
            pr = p.resolve()
        except OSError:
            return False
        for sk in skip_resolved:
            try:
                pr.relative_to(sk)
                return True
            except ValueError:
                continue
        return False

    mapping: Dict[str, Path] = {}
    for ft in src_root.rglob("*.ft"):
        if under_skip(ft):
            continue
        name = ft.name
        if name in mapping and mapping[name] != ft:
            print(f"⚠️  重复文件名 {name}，保留: {mapping[name]}，忽略: {ft}")
        else:
            mapping.setdefault(name, ft)
    return mapping


def overwrite_labels(
    source_map: Dict[str, Path],
    label_dir: Path,
    dry_run: bool,
) -> Tuple[int, int]:
    """将 source_map 中的 .ft 覆盖到 label_dir（需存在同名 .txt）。"""
    if not label_dir.is_dir():
        print(f"⚠️  跳过（目录不存在）: {label_dir}")
        return 0, 0

    copied = 0
    missing_src = 0  # 有 .txt 但源映射中无同名 .ft

    for txt in label_dir.glob("*.txt"):
        stem = txt.stem
        ft_name = f"{stem}.ft"
        if ft_name not in source_map:
            missing_src += 1
            continue
        dest_ft = label_dir / ft_name
        src_ft = source_map[ft_name]
        if dry_run:
            print(f"  [dry-run] {src_ft} -> {dest_ft}")
            copied += 1
        else:
            shutil.copy2(src_ft, dest_ft)
            copied += 1

    return copied, missing_src


def main() -> None:
    parser = argparse.ArgumentParser(description="用源目录中的 .ft 覆盖 train/valid labels")
    parser.add_argument(
        "--dataset-root",
        type=str,
        default="/root/autodl-tmp/calibration_dataset",
        help="仅用于扫描源 .ft；train/valid 目标路径仍为脚本内固定常量",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只打印将要执行的复制，不写盘",
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root).resolve()

    train_dir = TRAIN_LABELS_DIR.resolve()
    valid_dir = VALID_LABELS_DIR.resolve()

    skip_dirs: List[Path] = [train_dir, valid_dir]

    print("=" * 60)
    print("overwrite_ft.py")
    print(f"  扫描源根: {dataset_root}")
    print(f"  跳过目录: {skip_dirs}")
    print(f"  训练标签: {train_dir}")
    print(f"  验证标签: {valid_dir}")
    print("=" * 60)

    if not dataset_root.is_dir():
        print(f"❌ 源根不存在: {dataset_root}")
        sys.exit(1)

    source_map = build_source_map(dataset_root, skip_dirs)
    print(f"✅ 索引到 {len(source_map)} 个唯一 .ft 文件名\n")

    for name, dest_label_dir in [("train", train_dir), ("valid", valid_dir)]:
        c, missing = overwrite_labels(source_map, dest_label_dir, args.dry_run)
        print(f"[{name}] {dest_label_dir}")
        print(f"  覆盖/写入 .ft: {c}")
        print(f"  有 .txt 但源中无同名 .ft: {missing}")
        print()

    if args.dry_run:
        print("（dry-run，未写入磁盘）")
    else:
        print("✅ 完成。建议删除 labels.cache 后重新训练。")


if __name__ == "__main__":
    main()
