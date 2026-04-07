import argparse
import json
from pathlib import Path
import numpy as np

def compute_coefficients_interp(xy, terms=10, interp=True):
    # xy: [x0,y0,x1,y1,...] 归一化坐标
    x = np.array(xy[0::2], dtype=np.float32)
    y = np.array(xy[1::2], dtype=np.float32)
    if interp:
        x = np.concatenate([x, [x[0]]], dtype=np.float32)
        y = np.concatenate([y, [y[0]]], dtype=np.float32)
        ori = np.linspace(0, 1, x.shape[0], endpoint=True)
        gap = np.linspace(0, 1, terms * 2, endpoint=False)
        x = np.interp(gap, ori, x)
        y = np.interp(gap, ori, y)
    N = len(x)
    t = np.linspace(0, 2 * np.pi, N, endpoint=False)

    a0 = np.sum(x) / N
    c0 = np.sum(y) / N

    an = np.zeros(1 + terms, dtype=np.float32)
    bn = np.zeros(1 + terms, dtype=np.float32)
    cn = np.zeros(1 + terms, dtype=np.float32)
    dn = np.zeros(1 + terms, dtype=np.float32)

    # 只计算到 terms
    up = min(terms, N // 2)
    for k in range(1, up + 1):
        an[k] = 2.0 / N * np.sum(x * np.cos(k * t))
        bn[k] = 2.0 / N * np.sum(x * np.sin(k * t))
        cn[k] = 2.0 / N * np.sum(y * np.cos(k * t))
        dn[k] = 2.0 / N * np.sum(y * np.sin(k * t))

    # 输出 [a0,c0,a1,b1,c1,d1,...,a_terms,b_terms,c_terms,d_terms]
    out = [a0, c0]
    for k in range(1, terms + 1):
        out += [an[k], bn[k], cn[k], dn[k]]
    return out

def yolo_txt_to_ft(txt_path: Path, terms: int, stats: dict = None):
    """
    将 YOLO 标注文件转换为傅里叶系数文件（.ft）。

    stats 字典（可选）用于跨文件累计统计：
        stats['poly']  : 成功使用多边形轮廓的目标数
        stats['rect']  : 退化为矩形的目标数
        stats['rect_reasons']: 退化原因列表（(文件名, 行号, 原因)）
    """
    if stats is None:
        stats = {'poly': 0, 'rect': 0, 'rect_reasons': []}

    lines = [l.strip() for l in txt_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    ft_lines = []
    for line_no, ln in enumerate(lines, start=1):
        cols = ln.split()
        if len(cols) < 5:
            continue
        try:
            cls_id = int(float(cols[0]))
            cx, cy, w, h = map(float, cols[1:5])  # 归一化 [0,1]
        except ValueError:
            # 非 YOLO 格式的行（如说明文字）直接跳过
            stats['rect_reasons'].append(
                (txt_path.name, line_no, f'跳过非标注行: {ln[:40]!r}')
            )
            continue

        # ── 优先使用多边形轮廓（YOLO 实例分割格式：class x1 y1 x2 y2 ... xn yn）──
        use_rect = False
        rect_reason = ''

        if len(cols) >= 7 and (len(cols) - 1) % 2 == 0:
            poly_pts = list(map(float, cols[1:]))
            if len(poly_pts) >= 6:
                hull = poly_pts
                stats['poly'] += 1
            else:
                use_rect = True
                rect_reason = f'多边形点数不足（{len(poly_pts)//2} 个点，至少需要 3 个）'
        else:
            use_rect = True
            if len(cols) == 5:
                rect_reason = '检测格式（仅 cx cy w h），无多边形点'
            else:
                rect_reason = f'列数异常（{len(cols)} 列，不符合分割格式偶数点要求）'

        if use_rect:
            hull = [
                cx - w / 2, cy - h / 2,
                cx + w / 2, cy - h / 2,
                cx + w / 2, cy + h / 2,
                cx - w / 2, cy + h / 2,
            ]
            stats['rect'] += 1
            stats['rect_reasons'].append((txt_path.name, line_no, rect_reason))

        coefs = compute_coefficients_interp(hull, terms=terms, interp=True)
        ft_lines.append('{} {}'.format(cls_id, ' '.join(f'{v:.8f}' for v in coefs)))

    if ft_lines:
        txt_path.with_suffix('.ft').write_text('\n'.join(ft_lines), encoding='utf-8')

def _detect_json_format(data: dict) -> str:
    """自动判断 JSON 格式：返回 'labelme' 或 'coco'。"""
    if 'shapes' in data and 'imageWidth' in data:
        return 'labelme'
    if 'annotations' in data and 'images' in data:
        return 'coco'
    return 'unknown'


def _print_stats(stats: dict, source_desc: str, written: int):
    total = stats['poly'] + stats['rect']
    print(f'\n✅ 完成！{source_desc}  写入 {written} 个 .ft 文件，{total} 个目标。')
    print(f'   🔷 使用多边形轮廓: {stats["poly"]} 个  ({100*stats["poly"]/max(total,1):.1f}%)')
    print(f'   🟥 退化为矩形:     {stats["rect"]} 个  ({100*stats["rect"]/max(total,1):.1f}%)')
    if stats['rect'] > 0:
        print(f'\n⚠️  警告：有 {stats["rect"]} 个目标退化为矩形，高阶傅里叶系数将趋近于 0！')
        print('   这会导致模型无法学到手套/护目镜等复杂形状的边缘特征。\n')
        print('   退化详情（最多显示前 20 条）：')
        for info in stats['rect_reasons'][:20]:
            print(f'     {info}')
        if len(stats['rect_reasons']) > 20:
            print(f'     ... 还有 {len(stats["rect_reasons"]) - 20} 条未显示')


def labelme_json_to_ft(json_path: Path, output_dir: Path, terms: int,
                       class_names: list, stats: dict):
    """
    处理单个 LabelMe JSON 文件（一张图对应一个 JSON）。

    LabelMe JSON 结构：
      {
        "shapes": [
          {"label": "helmet",
           "points": [[x1,y1],[x2,y2],...],   ← 像素坐标
           "shape_type": "polygon"},           ← 也可能是 "rectangle"
          ...
        ],
        "imageWidth": 640,
        "imageHeight": 480,
        "imagePath": "img001.jpg"
      }

    class_names: 类名列表，顺序即 class_id，如 ["helmet","vest","glove","goggle",...]
                 若为空则按首次出现顺序自动分配 id（不稳定，建议显式传入）。
    """
    data = json.loads(json_path.read_text(encoding='utf-8'))
    W    = data.get('imageWidth',  640)
    H    = data.get('imageHeight', 480)
    stem = json_path.stem  # .ft 文件与 JSON 同名

    # 动态 class_names（仅在未显式指定时使用）
    _dyn_names = list(class_names)

    ft_lines = []
    for shape in data.get('shapes', []):
        label      = shape.get('label', '')
        shape_type = shape.get('shape_type', 'polygon')
        points     = shape.get('points', [])   # [[x1,y1],[x2,y2],...]

        # ── 类名 → ID ──────────────────────────────────────────────────────
        if label not in _dyn_names:
            _dyn_names.append(label)
        cls_id = _dyn_names.index(label)

        use_rect    = False
        rect_reason = ''

        if shape_type == 'polygon' and len(points) >= 3:
            # 像素坐标 → 归一化 [0,1]（展平为 [x1,y1,x2,y2,...]）
            hull = []
            for px, py in points:
                hull.append(px / W)
                hull.append(py / H)
            stats['poly'] += 1

        elif shape_type == 'rectangle' and len(points) == 2:
            # LabelMe 矩形：points = [[x1,y1],[x2,y2]]（对角线两点）
            (x1, y1), (x2, y2) = points
            x1, x2 = min(x1, x2) / W, max(x1, x2) / W
            y1, y2 = min(y1, y2) / H, max(y1, y2) / H
            hull = [x1, y1, x2, y1, x2, y2, x1, y2]
            use_rect    = True
            rect_reason = f'[{stem}.json  label={label}] rectangle 类型，无多边形轮廓'

        else:
            # 点数不足或不支持的 shape_type
            if len(points) < 3:
                xs = [p[0] / W for p in points] or [0.5]
                ys = [p[1] / H for p in points] or [0.5]
                cx = sum(xs) / len(xs)
                cy = sum(ys) / len(ys)
                hull = [cx-0.05, cy-0.05, cx+0.05, cy-0.05,
                        cx+0.05, cy+0.05, cx-0.05, cy+0.05]
            else:
                hull = [p[0]/W for p in points[:4]] + [p[1]/H for p in points[:4]]
            use_rect    = True
            rect_reason = (f'[{stem}.json  label={label}] '
                           f'shape_type={shape_type!r}，点数={len(points)}，退化为矩形')

        if use_rect:
            stats['rect'] += 1
            stats['rect_reasons'].append(rect_reason)

        coefs = compute_coefficients_interp(hull, terms=terms, interp=True)
        ft_lines.append('{} {}'.format(cls_id, ' '.join(f'{v:.8f}' for v in coefs)))

    if ft_lines:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / (stem + '.ft')).write_text('\n'.join(ft_lines), encoding='utf-8')
        return True
    return False


def coco_json_to_ft(json_path: Path, output_dir: Path, terms: int):
    """
    从 COCO 格式 JSON 文件读取分割标注，为每张图生成对应的 .ft 文件。

    COCO JSON 结构：
      {
        "images":      [{"id": 1, "file_name": "img001.jpg", "width": 640, "height": 480}, ...],
        "annotations": [{"image_id": 1, "category_id": 3,
                          "bbox": [x, y, w, h],          ← 像素坐标
                          "segmentation": [[x1,y1,x2,y2,...]]}, ...],  ← 像素坐标（可为空）
        "categories":  [{"id": 1, "name": "helmet"}, ...]
      }

    输出：output_dir/<stem>.ft，每行格式与 yolo_txt_to_ft 一致：
      <class_id> a0 c0 a1 b1 c1 d1 ...
    """
    data = json.loads(json_path.read_text(encoding='utf-8'))

    # ── 建立索引 ─────────────────────────────────────────────────────────────
    images      = {img['id']: img for img in data.get('images', [])}
    categories  = {cat['id']: idx for idx, cat in enumerate(data.get('categories', []))}
    # 按 image_id 分组 annotation
    ann_by_img  = {}
    for ann in data.get('annotations', []):
        ann_by_img.setdefault(ann['image_id'], []).append(ann)

    output_dir.mkdir(parents=True, exist_ok=True)

    stats = {'poly': 0, 'rect': 0, 'rect_reasons': []}
    written = 0

    for img_id, img_info in images.items():
        anns = ann_by_img.get(img_id, [])
        if not anns:
            continue

        W = img_info['width']
        H = img_info['height']
        stem = Path(img_info['file_name']).stem  # 与图片同名

        ft_lines = []
        for ann in anns:
            cls_id = categories.get(ann['category_id'], ann['category_id'] - 1)
            segs   = ann.get('segmentation', [])

            use_rect   = False
            rect_reason = ''

            # segmentation 可能是 [[x1,y1,...]] 或 RLE（dict，不支持）
            if segs and isinstance(segs, list) and isinstance(segs[0], list):
                # 取第一段（多段合并也可，这里取最长段）
                seg = max(segs, key=len)
                if len(seg) >= 6:
                    # 像素坐标归一化到 [0,1]
                    hull = []
                    for i in range(0, len(seg), 2):
                        hull.append(seg[i]     / W)
                        hull.append(seg[i + 1] / H)
                    stats['poly'] += 1
                else:
                    use_rect   = True
                    rect_reason = f'segmentation 点数不足（{len(seg)//2} 个点）'
            else:
                use_rect   = True
                if not segs:
                    rect_reason = '无 segmentation 字段，用 bbox 矩形代替'
                else:
                    rect_reason = 'segmentation 为 RLE 格式（不支持，用 bbox 矩形代替）'

            if use_rect:
                bx, by, bw, bh = ann['bbox']   # 像素坐标
                cx, cy = (bx + bw / 2) / W, (by + bh / 2) / H
                w,  h  = bw / W, bh / H
                hull = [
                    cx - w / 2, cy - h / 2,
                    cx + w / 2, cy - h / 2,
                    cx + w / 2, cy + h / 2,
                    cx - w / 2, cy + h / 2,
                ]
                stats['rect'] += 1
                stats['rect_reasons'].append((stem + '.ft', ann['id'], rect_reason))

            coefs = compute_coefficients_interp(hull, terms=terms, interp=True)
            ft_lines.append('{} {}'.format(cls_id, ' '.join(f'{v:.8f}' for v in coefs)))

        if ft_lines:
            (output_dir / (stem + '.ft')).write_text('\n'.join(ft_lines), encoding='utf-8')
            written += 1

    # ── 汇总报告 ─────────────────────────────────────────────────────────────
    total = stats['poly'] + stats['rect']
    print(f'\n✅ 完成！处理 COCO JSON：{json_path.name}')
    print(f'   输出目录：{output_dir}  （写入 {written} 个 .ft 文件）')
    _print_stats(stats, '', written)
    return stats


def main():
    ap = argparse.ArgumentParser(
        description='将 LabelMe JSON / COCO JSON / YOLO txt 标注转换为傅里叶系数文件（.ft）',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  # LabelMe：整个目录批量处理（.ft 输出到同一目录）
  python bbox2ft.py --json_dir autodl-tmp/calibration_dataset/train/labels_1 --terms 4

  # LabelMe：指定输出目录
  python bbox2ft.py --json_dir labels_1 --output_dir labels_1 --classes helmet vest glove goggle --terms 4

  # COCO 单 JSON 文件
  python bbox2ft.py --json train.json --output_dir labels/train --terms 4

  # YOLO txt 目录
  python bbox2ft.py --labels_dir labels/train --terms 4
        """
    )
    # ── LabelMe JSON 目录模式（推荐，一图一 JSON）────────────────────────
    ap.add_argument('--json_dir', type=str, default=None,
                    help='LabelMe JSON 目录，批量处理其中所有 .json 文件')
    ap.add_argument('--classes', type=str, nargs='+', default=[],
                    help='类名列表（顺序即 class_id），如: --classes helmet vest glove goggle\n'
                         '不指定时按首次出现顺序自动分配（建议显式传入保证一致性）')
    # ── COCO 单 JSON 模式 ─────────────────────────────────────────────────
    ap.add_argument('--json', type=str, default=None,
                    help='COCO 格式 JSON 文件路径')
    # ── YOLO txt 模式 ─────────────────────────────────────────────────────
    ap.add_argument('--labels_dir', type=str, default=None,
                    help='YOLO txt 标注目录')
    ap.add_argument('--recursive', action='store_true',
                    help='递归处理子目录（仅 --labels_dir 模式）')
    # ── 通用 ──────────────────────────────────────────────────────────────
    ap.add_argument('--output_dir', type=str, default=None,
                    help='.ft 输出目录（默认与输入同级）')
    ap.add_argument('--terms', type=int, default=4,
                    help='傅里叶项数，需与训练 ft_coef 一致（默认 4）')
    args = ap.parse_args()

    # ══════════════════════════════════════════════════════════════════════
    if args.json_dir:
        # ── LabelMe 目录模式 ──────────────────────────────────────────────
        json_dir = Path(args.json_dir).resolve()
        output_dir = Path(args.output_dir).resolve() if args.output_dir else json_dir

        if not json_dir.exists():
            print(f'❌ 目录不存在：{json_dir}')
            print(f'   当前工作目录：{Path.cwd()}')
            return

        files = sorted(json_dir.glob('*.json'))

        if not files:
            all_json = list(json_dir.rglob('*.json'))
            print(f'❌ 在 {json_dir} 中未找到 .json 文件（非递归搜索）')
            if all_json:
                print(f'   子目录中发现 {len(all_json)} 个 .json，请加 --recursive：')
                for f in all_json[:5]:
                    print(f'     {f.relative_to(json_dir)}')
            else:
                print(f'   目录内容（前10项）：')
                for item in list(json_dir.iterdir())[:10]:
                    print(f'     {"[目录]" if item.is_dir() else "[文件]"} {item.name}')
            return

        # 先扫第一个文件判断格式
        sample = json.loads(files[0].read_text(encoding='utf-8'))
        fmt    = _detect_json_format(sample)

        if fmt == 'coco':
            print(f'检测到 COCO 格式，请改用 --json {files[0]} 处理')
            return

        print(f'检测到 LabelMe 格式，共 {len(files)} 个 JSON 文件')
        if args.classes:
            print(f'类名映射: {dict(enumerate(args.classes))}')
        else:
            print('⚠️  未指定 --classes，将按首次出现顺序自动分配 class_id（可能不稳定）')

        class_names = list(args.classes)   # 可为空，labelme_json_to_ft 内动态追加
        stats   = {'poly': 0, 'rect': 0, 'rect_reasons': []}
        written = 0
        for p in files:
            ok = labelme_json_to_ft(p, output_dir, args.terms, class_names, stats)
            if ok:
                written += 1

        _print_stats(stats, f'LabelMe 目录 {json_dir.name}', written)
        if args.classes:
            print(f'\n📋 最终类名映射：{dict(enumerate(class_names))}')

    # ══════════════════════════════════════════════════════════════════════
    elif args.json:
        # ── 单个 JSON：自动判断 LabelMe / COCO ───────────────────────────
        json_path  = Path(args.json)
        output_dir = Path(args.output_dir) if args.output_dir else json_path.parent
        data       = json.loads(json_path.read_text(encoding='utf-8'))
        fmt        = _detect_json_format(data)

        if fmt == 'labelme':
            print(f'检测到 LabelMe 格式：{json_path.name}')
            if not args.classes:
                print('⚠️  未指定 --classes，将按首次出现顺序自动分配 class_id')
            class_names = list(args.classes)
            stats   = {'poly': 0, 'rect': 0, 'rect_reasons': []}
            ok      = labelme_json_to_ft(json_path, output_dir, args.terms, class_names, stats)
            _print_stats(stats, json_path.name, 1 if ok else 0)
            print(f'📋 类名映射：{dict(enumerate(class_names))}')

        elif fmt == 'coco':
            coco_json_to_ft(json_path, output_dir, terms=args.terms)

        else:
            print(f'❌ 无法识别 JSON 格式，请检查文件：{json_path}')

    # ══════════════════════════════════════════════════════════════════════
    elif args.labels_dir:
        # ── YOLO txt 模式 ─────────────────────────────────────────────────
        root    = Path(args.labels_dir)
        pattern = '**/*.txt' if args.recursive else '*.txt'
        files   = list(root.glob(pattern))

        stats = {'poly': 0, 'rect': 0, 'rect_reasons': []}
        for p in files:
            yolo_txt_to_ft(p, terms=args.terms, stats=stats)

        _print_stats(stats, f'YOLO txt 目录 {root.name}，{len(files)} 个文件', 0)

    else:
        ap.print_help()


if __name__ == '__main__':
    main()