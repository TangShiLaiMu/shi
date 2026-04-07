import pandas as pd

df = pd.read_csv('runs/results43.csv')

print('='*80)
print('Results43 Training Analysis')
print('='*80)
print(f'\n总Epoch数: {len(df)}')
print(f'\n最新10个epoch的mAP50-95:')
print(df[['epoch', 'metrics/mAP50-95(B)']].tail(10).to_string(index=False))

print(f'\n关键指标:')
print(f'  最佳mAP50-95: {df["metrics/mAP50-95(B)"].max():.5f} (epoch {df["metrics/mAP50-95(B)"].idxmax()+1})')
print(f'  最新mAP50-95: {df["metrics/mAP50-95(B)"].iloc[-1]:.5f} (epoch {len(df)})')
print(f'  最佳mAP50: {df["metrics/mAP50(B)"].max():.5f}')
print(f'  最新mAP50: {df["metrics/mAP50(B)"].iloc[-1]:.5f}')

print(f'\nPrecision/Recall:')
print(f'  最新Precision: {df["metrics/precision(B)"].iloc[-1]:.3f}')
print(f'  最新Recall: {df["metrics/recall(B)"].iloc[-1]:.3f}')

print(f'\nLoss趋势:')
print(f'  box_loss: {df["train/box_loss"].iloc[0]:.3f} → {df["train/box_loss"].iloc[-1]:.3f}')
print(f'  cls_loss: {df["train/cls_loss"].iloc[0]:.3f} → {df["train/cls_loss"].iloc[-1]:.3f}')
print(f'  dfl_loss: {df["train/dfl_loss"].iloc[0]:.3f} → {df["train/dfl_loss"].iloc[-1]:.3f}')

print(f'\nmAP增长趋势:')
print(f'  Epoch 1-10: {df["metrics/mAP50-95(B)"].iloc[0]:.3f} → {df["metrics/mAP50-95(B)"].iloc[9]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[9]-df["metrics/mAP50-95(B)"].iloc[0])*100:.1f}%)')
print(f'  Epoch 10-30: {df["metrics/mAP50-95(B)"].iloc[9]:.3f} → {df["metrics/mAP50-95(B)"].iloc[29]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[29]-df["metrics/mAP50-95(B)"].iloc[9])*100:.1f}%)')
print(f'  Epoch 30-55: {df["metrics/mAP50-95(B)"].iloc[29]:.3f} → {df["metrics/mAP50-95(B)"].iloc[-1]:.3f} (+{(df["metrics/mAP50-95(B)"].iloc[-1]-df["metrics/mAP50-95(B)"].iloc[29])*100:.1f}%)')

print('\n' + '='*80)
