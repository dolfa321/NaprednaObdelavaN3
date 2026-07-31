import os
import numpy as np
import torch
import cv2
from pathlib import Path
from train_unet import TextDataset, device
from unet import UNetLite

out = Path('eval_thresholds_output')
out.mkdir(exist_ok=True)

ckpt = Path('best_model.pth')
if not ckpt.exists():
    print('No checkpoint best_model.pth found')
    raise SystemExit(1)

# load model
model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
ck = torch.load(str(ckpt), map_location=device)
if 'model_state_dict' in ck:
    model.load_state_dict(ck['model_state_dict'])
elif 'model_state' in ck:
    model.load_state_dict(ck['model_state'])
else:
    try:
        model.load_state_dict(ck)
    except Exception as e:
        print('Failed to load checkpoint:', e)
        raise

model.eval()

# dataset
ds = TextDataset('out_dataset/test', augment=False)
if len(ds)==0:
    ds = TextDataset('out_dataset/train', augment=False)

N = min(50, len(ds))
thresholds = [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1]

def iou_np(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = (pred & gt).sum()
    union = (pred | gt).sum()
    return float(inter) / union if union>0 else 1.0

def dice_np(pred, gt):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    inter = (pred & gt).sum()
    return 2*inter / (pred.sum() + gt.sum()) if (pred.sum()+gt.sum())>0 else 1.0

results = {t: [] for t in thresholds}
results_mean = {}

for idx in range(N):
    img, gt = ds[idx]
    img_np = (img.permute(1,2,0).numpy() * 255).astype(np.uint8)
    gt_np = (gt.squeeze(0).numpy() > 0.5).astype(np.uint8)
    x = img.unsqueeze(0).to(device)
    with torch.no_grad():
        out_logits = model(x)
        probs = torch.sigmoid(out_logits)[0,0].cpu().numpy()
    # save prob as heatmap
    prob_img = (probs*255).astype(np.uint8)
    cv2.imwrite(str(out/f'sample_{idx:03d}_probs.png'), prob_img)
    cv2.imwrite(str(out/f'sample_{idx:03d}_input.png'), cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out/f'sample_{idx:03d}_gt.png'), (gt_np*255).astype(np.uint8))

    for t in thresholds:
        pred = (probs >= t).astype(np.uint8)
        i = iou_np(pred, gt_np)
        d = dice_np(pred, gt_np)
        results[t].append((i,d))
        # save overlay for first few thresholds for first few samples
        if idx<10 and t in [0.5, 0.3, 0.2]:
            overlay = img_np.copy().astype(np.float32)/255.0
            # red overlay for pred
            overlay[pred==1] = [1.0, 0, 0]
            out_img = (overlay*255).astype(np.uint8)
            cv2.imwrite(str(out/f'sample_{idx:03d}_pred_t{int(t*100)}.png'), cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR))

# summarize
print('Threshold	IoU_mean	IoU_std	Dice_mean	Dice_std	n')
for t in thresholds:
    arr = np.array(results[t])
    i_mean = arr[:,0].mean()
    i_std = arr[:,0].std()
    d_mean = arr[:,1].mean()
    d_std = arr[:,1].std()
    print(f'{t:.2f}\t{i_mean:.4f}\t{i_std:.4f}\t{d_mean:.4f}\t{d_std:.4f}\t{len(arr)}')

print('\nSaved outputs to', out)

