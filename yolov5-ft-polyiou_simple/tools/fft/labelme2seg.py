"""
LabelMe JSON  →  YOLO 分割 TXT 转换器

输出格式（YOLO segmentation）：
  <class_id> x1 y1 x2 y2 ... xn yn   ← 归一化 [0,1]，每行一个目标

转换后直接用：
  python bbox2ft.py --labels_dir <output_dir> --terms 4
"""
import argparse
import json
from pathlib import Path


def convert_one(json_path: Path, output_dir: Path,
                class_names: list, stats: dict):
    """
    将单个 LabelMe JSON 转换为一个 YOLO 分割 TXT 文件。
    class_names 允许动态追加（首次出现自动注册）。
    """
    data   = json.loads(json_path.read_text(encoding='utf-8'))
    W      = data.get('imageWidth',  640)
    H      = data.get('imageHeight', 480)
    shapes = data.get('shapes', [])

    if not shapes:
        stats['skipped'] += 1
        return

    lines = []
    for shape in shapes:
        label      = shape.get('label', '')
        shape_type = shape.get('shape_type', 'polygon')
        points     = shape.get('points', [])   # [[x1,y1], [x2,y2], ...]

        # ── class_id ────────────────────────────────────────────────────
        if label not in class_names:
            class_names.append(label)
        cls_id = class_names.index(label)

        # ── 多边形点 → 归一化坐标 ────────────────────────────────────────
        if shape_type == 'polygon' and len(points) >= 3:
            coords = []
            for px, py in points:
                coords.append(f'{px/W:.6f}')
                coords.append(f'{py/H:.6f}')
            lines.append(f'{cls_id} ' + ' '.join(coords))
            stats['poly'] += 1

        elif shape_type == 'rectangle' and len(points) == 2:
            # LabelMe 矩形：两个对角点 → 4 个顶点多边形
            (x1, y1), (x2, y2) = points
            x1, x2 = min(x1, x2) / W, max(x1, x2) / W
            y1, y2 = min(y1, y2) / H, max(y1, y2) / H
            coords = [f'{x1:.6f}', f'{y1:.6f}',
                      f'{x2:.6f}', f'{y1:.6f}',
                      f'{x2:.6f}', f'{y2:.6f}',
                      f'{x1:.6f}', f'{y2:.6f}']
            lines.append(f'{cls_id} ' + ' '.join(coords))
            stats['rect_fallback'] += 1
            print(f'  ⚠️  {json_path.name}  label={label!r}  rectangle → 4点矩形')

        else:
            stats['skipped_shape'] += 1
            print(f'  ⚠️  {json_path.name}  label={label!r}  '
                  f'shape_type={shape_type!r} 点数={len(points)}，已跳过')
            continue

    if lines:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_txt = output_dir / (json_path.stem + '.txt')
        out_txt.write_text('\n'.join(lines), encoding='utf-8')
        stats['written'] += 1


def main():
    ap = argparse.ArgumentParser(
        description='LabelMe JSON 目录 → YOLO 分割 TXT',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例：
  # 转换，.txt 输出到同目录（覆盖原来的检测 txt）
  python labelme2seg.py \\
      --json_dir autodl-tmp/calibration_dataset/train/labels_1 \\
      --classes helmet vest glove goggle hardhat boot

  # 输出到单独目录（不覆盖原文件）
  python labelme2seg.py \\
      --json_dir labels_1 \\
      --output_dir labels_1_seg \\
      --classes helmet vest glove goggle

  # 转换完后立即生成 .ft 文件
  python bbox2ft.py --labels_dir labels_1_seg --terms 4
        """
    )
    ap.add_argument('--json_dir',   required=True,
                    help='LabelMe JSON 所在目录')
    ap.add_argument('--output_dir', default=None,
                    help='.txt 输出目录（默认与 json_dir 相同）')
    ap.add_argument('--classes',    nargs='+', default=[],
                    help='类名列表，顺序即 class_id，如: helmet vest glove goggle\n'
                         '不指定则按首次出现顺序自动分配（建议显式传入）')
    ap.add_argument('--recursive', action='store_true',
                    help='递归搜索子目录中的 .json 文件')
    args = ap.parse_args()

    json_dir = Path(args.json_dir).resolve()   # 转为绝对路径，避免相对路径歧义

    if not json_dir.exists():
        print(f'❌ 目录不存在：{json_dir}')
        print(f'   （你输入的原始路径：{args.json_dir}）')
        print(f'   当前工作目录：{Path.cwd()}')
        return

    pattern = '**/*.json' if args.recursive else '*.json'
    files   = sorted(json_dir.glob(pattern))

    if not files:
        # 给出更有帮助的诊断信息
        all_files = list(json_dir.rglob('*.json'))
        print(f'❌ 在 {json_dir} 中未找到 .json 文件（非递归）')
        if all_files:
            print(f'   但子目录中找到了 {len(all_files)} 个 .json，请加上 --recursive 参数：')
            for f in all_files[:5]:
                print(f'     {f.relative_to(json_dir)}')
            if len(all_files) > 5:
                print(f'     ... 还有 {len(all_files)-5} 个')
        else:
            all_items = list(json_dir.iterdir())
            print(f'   目录内容（前10项）：')
            for item in all_items[:10]:
                print(f'     {"[目录]" if item.is_dir() else "[文件]"} {item.name}')
        return

    output_dir = Path(args.output_dir).resolve() if args.output_dir else json_dir

    class_names = list(args.classes)
    stats = {
        'written':       0,
        'poly':          0,
        'rect_fallback': 0,
        'skipped':       0,
        'skipped_shape': 0,
    }

    for p in files:
        convert_one(p, output_dir, class_names, stats)

    total = stats['poly'] + stats['rect_fallback']
    print(f'\n✅ 完成！处理 {len(files)} 个 JSON，写入 {stats["written"]} 个 TXT。')
    print(f'   🔷 polygon（多边形）: {stats["poly"]} 个  ({100*stats["poly"]/max(total,1):.1f}%)')
    print(f'   🟥 rectangle（矩形）: {stats["rect_fallback"]} 个  ({100*stats["rect_fallback"]/max(total,1):.1f}%)')
    if stats['skipped_shape']:
        print(f'   ⚫ 跳过（不支持的形状）: {stats["skipped_shape"]} 个')

    if stats['rect_fallback'] > 0:
        print('\n⚠️  rectangle 目标已转为 4 点矩形多边形，高阶傅里叶系数仍趋近于 0。')
        print('   建议在 LabelMe 中改用 Polygon 工具重新标注手套/护目镜等复杂形状。')

    print(f'\n📋 类名 → ID 映射（共 {len(class_names)} 类）：')
    for i, name in enumerate(class_names):
        print(f'   {i}: {name}')

    print(f'\n▶  下一步生成 .ft 文件：')
    print(f'   python bbox2ft.py --labels_dir {output_dir} --terms 4')


if __name__ == '__main__':
    main()
