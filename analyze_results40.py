import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('runs/results40.csv')
df.columns = df.columns.str.strip()

print("="*80)
print("Results40 Training Analysis")
print("="*80)
print()

# Basic stats
total_epochs = len(df)
print(f"Total epochs trained: {total_epochs}")
print()

# Performance milestones
print("Performance Milestones:")
print(f"  Epoch 1:  mAP50-95 = {df.iloc[0]['metrics/mAP50-95(B)']:.5f}")
print(f"  Epoch 10: mAP50-95 = {df.iloc[9]['metrics/mAP50-95(B)']:.5f}")
print(f"  Epoch 20: mAP50-95 = {df.iloc[19]['metrics/mAP50-95(B)']:.5f}")
print(f"  Epoch 30: mAP50-95 = {df.iloc[29]['metrics/mAP50-95(B)']:.5f}")
if total_epochs >= 38:
    print(f"  Epoch 38: mAP50-95 = {df.iloc[37]['metrics/mAP50-95(B)']:.5f}")
print()

best_idx = df['metrics/mAP50-95(B)'].idxmax()
best_map = df['metrics/mAP50-95(B)'].max()
print(f"Best mAP50-95: {best_map:.5f} at epoch {best_idx+1}")
print()

# Compare with results39
print("="*80)
print("Comparison with Results39 (Pure Fourier)")
print("="*80)
print()
print("Results39 milestones:")
print("  Epoch 1:  mAP50-95 = 0.00219")
print("  Epoch 10: mAP50-95 = 0.22439")
print("  Epoch 30: mAP50-95 = 0.31475")
print("  Epoch 80: mAP50-95 = 0.39055 (BEST)")
print()

print("Results40 (Edge+Fourier) progress:")
if total_epochs >= 10:
    ratio_10 = df.iloc[9]['metrics/mAP50-95(B)'] / 0.22439
    print(f"  Epoch 10: {df.iloc[9]['metrics/mAP50-95(B)']:.5f} ({ratio_10*100:.1f}% of results39)")
if total_epochs >= 30:
    ratio_30 = df.iloc[29]['metrics/mAP50-95(B)'] / 0.31475
    print(f"  Epoch 30: {df.iloc[29]['metrics/mAP50-95(B)']:.5f} ({ratio_30*100:.1f}% of results39)")
print()

# Convergence rate
print("="*80)
print("Convergence Analysis")
print("="*80)
print()

if total_epochs >= 20:
    growth_1_10 = df.iloc[9]['metrics/mAP50-95(B)'] - df.iloc[0]['metrics/mAP50-95(B)']
    growth_10_20 = df.iloc[19]['metrics/mAP50-95(B)'] - df.iloc[9]['metrics/mAP50-95(B)']
    
    print(f"Growth rate (Epoch 1-10):  +{growth_1_10:.5f} ({growth_1_10/10:.5f} per epoch)")
    print(f"Growth rate (Epoch 10-20): +{growth_10_20:.5f} ({growth_10_20/10:.5f} per epoch)")
    
    if total_epochs >= 30:
        growth_20_30 = df.iloc[29]['metrics/mAP50-95(B)'] - df.iloc[19]['metrics/mAP50-95(B)']
        print(f"Growth rate (Epoch 20-30): +{growth_20_30:.5f} ({growth_20_30/10:.5f} per epoch)")
    print()

# Fourier loss analysis
print("="*80)
print("Fourier Loss Analysis")
print("="*80)
print()
print("First epoch:")
print(f"  ft_xy_loss:    {df.iloc[0]['train/ft_xy_loss']:.5f}")
print(f"  ft_coef_loss:  {df.iloc[0]['train/ft_coef_loss']:.5f}")
print(f"  ft_total_loss: {df.iloc[0]['train/ft_total_loss']:.5f}")
print()

if total_epochs >= 38:
    print(f"Epoch 38:")
    print(f"  ft_xy_loss:    {df.iloc[37]['train/ft_xy_loss']:.5f}")
    print(f"  ft_coef_loss:  {df.iloc[37]['train/ft_coef_loss']:.5f}")
    print(f"  ft_total_loss: {df.iloc[37]['train/ft_total_loss']:.5f}")
    print()

# Problem diagnosis
print("="*80)
print("Problem Diagnosis")
print("="*80)
print()

if best_map < 0.20:
    print("ISSUE: Extremely slow convergence!")
    print()
    print("Possible causes:")
    print("  1. Edge modules (OptimizedGSCNN_edge + EdgeFusion) add complexity")
    print("  2. Feature separation may need more epochs to converge")
    print("  3. Learning rate may be too low")
    print("  4. Edge feature extraction conflicts with Fourier learning")
    print()
    
    print("Recommendations:")
    print("  1. Train longer: 100-150 epochs (currently at {})".format(total_epochs))
    print("  2. Increase learning rate: lr0=0.015 or 0.02")
    print("  3. Try simpler architecture first:")
    print("     - Use yolov8n-Fourier-Separated (no edge modules)")
    print("     - Verify Fourier works alone before adding edge")
    print("  4. Consider removing edge modules temporarily")
    print()
else:
    print("Convergence is progressing, but slower than expected.")
    print("Consider training to 100+ epochs.")

print("="*80)
