import argparse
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

def yolo_txt_to_ft(txt_path: Path, terms: int):
    lines = [l.strip() for l in txt_path.read_text(encoding='utf-8').splitlines() if l.strip()]
    ft_lines = []
    for ln in lines:
        cols = ln.split()
        if len(cols) < 5:
            continue
        cls_id = int(float(cols[0]))
        cx, cy, w, h = map(float, cols[1:5])  # 归一化 [0,1]
        # 矩形四点（归一化）
        hull = [
            cx - w / 2, cy - h / 2,
            cx + w / 2, cy - h / 2,
            cx + w / 2, cy + h / 2,
            cx - w / 2, cy + h / 2,
        ]
        coefs = compute_coefficients_interp(hull, terms=terms, interp=True)
        ft_lines.append('{} {}'.format(cls_id, ' '.join(f'{v:.8f}' for v in coefs)))

    if ft_lines:
        txt_path.with_suffix('.ft').write_text('\n'.join(ft_lines), encoding='utf-8')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels_dir', type=str, required=True, help='YOLO标签目录（含*.txt）')
    ap.add_argument('--terms', type=int, default=10, help='傅里叶项数，需与训练 ft_coef 一致')
    ap.add_argument('--recursive', action='store_true', help='递归处理子目录')
    args = ap.parse_args()

    root = Path(args.labels_dir)
    pattern = '**/*.txt' if args.recursive else '*.txt'
    files = list(root.glob(pattern))
    for p in files:
        yolo_txt_to_ft(p, terms=args.terms)
    print(f'Done. Processed {len(files)} txt files.')

if __name__ == '__main__':
    main()