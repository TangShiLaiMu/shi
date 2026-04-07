import pandas as pd

df = pd.read_csv('runs/results43.csv')
df.columns = df.columns.str.strip()  # 移除空格

print('='*80)
print('Results43 Training Analysis')
print('='*80)
print(f'\nTotal Epochs: {len(df)}')

# 查看最新10个epoch
print(f'\nLast 10 epochs mAP50-95:')
for i in range(max(0, len(df)-10), len(df)):
    epoch = df.iloc[i]['epoch']
    map = df.iloc[i]['metrics/mAP50-95(B)']
    print(f'  Epoch {int(epoch):2d}: {map:.5f}')

print(f'\nKey Metrics:')
print(f'  Best mAP50-95: {df["metrics/mAP50-95(B)"].max():.5f} (epoch {df["metrics/mAP50-95(B)"].idxmax()+1})')
print(f'  Latest mAP50-95: {df["metrics/mAP50-95(B)"].iloc[-1]:.5f} (epoch {len(df)})')
print(f'  Best mAP50: {df["metrics/mAP50(B)"].max():.5f}')
print(f'  Latest mAP50: {df["metrics/mAP50(B)"].iloc[-1]:.5f}')

print(f'\nPrecision/Recall:')
print(f'  Latest Precision: {df["metrics/precision(B)"].iloc[-1]:.3f}')
print(f'  Latest Recall: {df["metrics/recall(B)"].iloc[-1]:.3f}')

print(f'\nLoss Trend:')
print(f'  box_loss: {df["train/box_loss"].iloc[0]:.3f} -> {df["train/box_loss"].iloc[-1]:.3f}')
print(f'  cls_loss: {df["train/cls_loss"].iloc[0]:.3f} -> {df["train/cls_loss"].iloc[-1]:.3f}')
print(f'  dfl_loss: {df["train/dfl_loss"].iloc[0]:.3f} -> {df["train/dfl_loss"].iloc[-1]:.3f}')

print(f'\nmAP Growth Trend:')
if len(df) >= 10:
    print(f'  Epoch 1-10: {df["metrics/mAP50-95(B)"].iloc[0]:.3f} -> {df["metrics/mAP50-95(B)"].iloc[9]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[9]-df["metrics/mAP50-95(B)"].iloc[0])*100:.1f}%)')
if len(df) >= 30:
    print(f'  Epoch 10-30: {df["metrics/mAP50-95(B)"].iloc[9]:.3f} -> {df["metrics/mAP50-95(B)"].iloc[29]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[29]-df["metrics/mAP50-95(B)"].iloc[9])*100:.1f}%)')
if len(df) >= 55:
    print(f'  Epoch 30-55: {df["metrics/mAP50-95(B)"].iloc[29]:.3f} -> {df["metrics/mAP50-95(B)"].iloc[-1]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[-1]-df["metrics/mAP50-95(B)"].iloc[29])*100:.1f}%)')

print('\n' + '='*80)
print('\n DIAGNOSIS:')
print('  mAP50-95 = 0.171 is VERY LOW (target: 0.60+)')
print('  Edge contribution ratio = 53-61% is TOO HIGH (target: 10-20%)')
print('  Gradient fix works (0.163->0.171) but NOT ENOUGH')
print('='*80)
