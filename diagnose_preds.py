import os
import numpy as np
import torch
from pathlib import Path
import cv2

# Import model and TextDataset from train_unet (file in same folder)
from train_unet import TextDataset, device
from unet import UNetLite

out_dir = Path('diagnose_output')
out_dir.mkdir(exist_ok=True)

# Pick a few samples from test set (or train if test empty)
for dataset_name in ('out_dataset/test', 'out_dataset/train'):
    if Path(dataset_name).exists():
        data_root = dataset_name
        break
else:
    raise SystemExit('No out_dataset found')

ds = TextDataset(data_root, augment=False)
print('Dataset size:', len(ds))
if len(ds) == 0:
    raise SystemExit('Dataset empty')

# Choose up to 3 samples
indices = list(range(min(3, len(ds))))

# Load model
model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
ckpt_path = Path('best_model.pth')
if ckpt_path.exists():
    print('Loading checkpoint', ckpt_path)
    checkpoint = torch.load(str(ckpt_path), map_location=device)
    # try different key names
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    elif 'model_state' in checkpoint:
        model.load_state_dict(checkpoint['model_state'])
    else:
        try:
            model.load_state_dict(checkpoint)
        except Exception as e:
            print('Could not load checkpoint into model:', e)
else:
    print('No checkpoint found; using untrained model')

model.eval()

for i in indices:
    img, mask = ds[i]
    img_np = img.permute(1,2,0).numpy()
    mask_np = mask.squeeze().numpy()
    x = img.unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(x)
        probs = torch.sigmoid(out).cpu().numpy()[0,0]
    print(f'Sample {i}: probs min={probs.min():.6f} max={probs.max():.6f} mean={probs.mean():.6f}')
    # save inputs and outputs
    in_path = out_dir / f'sample_{i}_input.png'
    gt_path = out_dir / f'sample_{i}_gt.png'
    prob_path = out_dir / f'sample_{i}_probs.png'
    pred_path = out_dir / f'sample_{i}_pred.png'
    cv2.imwrite(str(in_path), cv2.cvtColor((img_np*255).astype('uint8'), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(gt_path), (mask_np*255).astype('uint8'))
    cv2.imwrite(str(prob_path), (probs*255).astype('uint8'))
    pred = (probs >= 0.5).astype('uint8')*255
    cv2.imwrite(str(pred_path), pred)
    print('Saved:', in_path, gt_path, prob_path, pred_path)

print('Diagnostic images saved to', out_dir)

