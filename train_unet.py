import os
import shutil
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchinfo import summary
import random
import matplotlib.pyplot as plt
from tqdm import tqdm
import json
from pathlib import Path

from unet import UNetLite

# Target image size (width x height). Can be overridden with env var IMAGE_SIZE
IMAGE_SIZE = int(os.environ.get('IMAGE_SIZE', '256'))

# Threshold used everywhere to turn probabilities into a binary mask
PRED_THRESHOLD = 0.5


def get_device():
    """Prefer CUDA (e.g. Google Colab GPU), then DirectML (AMD GPU on Windows), then CPU."""
    if torch.cuda.is_available():
        print('Using CUDA device:', torch.cuda.get_device_name(0))
        return torch.device('cuda')
    try:
        import torch_directml
        dev = torch_directml.device()
        print('Using DirectML device:', torch_directml.device_name(dev))
        return dev
    except Exception:
        pass
    print('Using CPU device')
    return torch.device('cpu')


def get_checkpoint_base_dir():
    """Directory for checkpoints/metrics. On Colab, mounts Google Drive so
    they survive a runtime restart/disconnect. Override with CHECKPOINT_DIR.
    best_model.pth is intentionally NOT moved here - it stays in the repo
    working dir so it can be committed/pushed as before.
    """
    override = os.environ.get('CHECKPOINT_DIR')
    if override:
        return Path(override)
    try:
        import google.colab  # noqa: F401
    except ImportError:
        return Path('.')

    drive_root = Path('/content/drive/MyDrive')
    if not drive_root.is_dir():
        try:
            from google.colab import drive
            drive.mount('/content/drive', force_remount=False)
        except Exception as e:
            print(f'(Could not mount Google Drive automatically: {e})')
            print("If running from a terminal, mount it once in a notebook cell first:")
            print("  from google.colab import drive; drive.mount('/content/drive')")
            print('Falling back to local checkpoints/ (will NOT survive a runtime restart).')
            return Path('.')

    drive_dir = drive_root / 'unet_text_segmentation'
    drive_dir.mkdir(parents=True, exist_ok=True)
    return drive_dir


device = get_device()
print(f'IMAGE_SIZE = {IMAGE_SIZE}')


class TextDataset(Dataset):
    def __init__(self, data_dir, augment=False):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / 'images'
        self.mask_dir = self.data_dir / 'masks'
        self.image_files = sorted(list(self.image_dir.glob('*.png')))
        self.augment = augment

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = self.image_files[idx]
        # generate_dataset.py saves images as image_XXXXXX.png and masks as mask_XXXXXX.png
        mask_name = img_path.name.replace('image_', 'mask_', 1)
        mask_path = self.mask_dir / mask_name

        if not img_path.exists() or not mask_path.exists():
            raise FileNotFoundError(
                f"Missing image or mask file for index {idx}:\n  image: {img_path}\n  mask: {mask_path}"
            )

        image = cv2.imread(str(img_path))
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            raise RuntimeError(f"Failed to load image or mask at index {idx}: {img_path}, {mask_path}")

        if image.shape[0] != IMAGE_SIZE or image.shape[1] != IMAGE_SIZE:
            image = cv2.resize(image, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)
        if mask.shape[0] != IMAGE_SIZE or mask.shape[1] != IMAGE_SIZE:
            mask = cv2.resize(mask, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_LINEAR)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        mask = mask.astype(np.float32) / 255.0

        if self.augment:
            if random.random() > 0.5:
                image = cv2.flip(image, 1)
                mask = cv2.flip(mask, 1)
            if random.random() > 0.5:
                image = cv2.flip(image, 0)
                mask = cv2.flip(mask, 0)
            if random.random() > 0.5:
                angle = random.uniform(-15, 15)
                h, w = image.shape[:2]
                center = (w // 2, h // 2)
                M = cv2.getRotationMatrix2D(center, angle, 1.0)
                image = cv2.warpAffine(image, M, (w, h))
                mask = cv2.warpAffine(mask, M, (w, h))

        image = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float()
        mask = torch.from_numpy(np.ascontiguousarray(mask)).unsqueeze(0).float()

        return image, mask


def dice_coefficient(logits, target, smooth=1e-7, threshold=PRED_THRESHOLD):
    pred = (torch.sigmoid(logits) > threshold).float()
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)


def iou_score(logits, target, smooth=1e-7, threshold=PRED_THRESHOLD):
    pred = (torch.sigmoid(logits) > threshold).float()
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    union = pred_flat.sum() + target_flat.sum() - intersection
    return (intersection + smooth) / (union + smooth)


def train_model():
    # Training parameters (see navodila): Adam, lr=1e-4, BCEWithLogitsLoss, batch=32, >=1000 epochs
    BATCH_SIZE = int(os.environ.get('BATCH_SIZE', '32'))
    LR = float(os.environ.get('LR', '0.0001'))
    MAX_EPOCHS = int(os.environ.get('MAX_EPOCHS', '1000'))

    train_dataset = TextDataset('out_dataset/train', augment=True)
    val_dataset = TextDataset('out_dataset/val')

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=False)

    # Estimate positive-pixel fraction to weight BCE against class imbalance
    # (text pixels are a small minority of each image) - stays a plain
    # BCEWithLogitsLoss, just with a weighted positive class.
    def estimate_pos_fraction(ds, max_samples=500):
        total_pos = 0
        total_pix = 0
        n = min(len(ds), max_samples)
        for i in range(n):
            _, m = ds[i]
            arr = m.numpy()
            total_pos += float((arr > 0.5).sum())
            total_pix += arr.size
        return total_pos / total_pix if total_pix else 0.0

    pos_frac = estimate_pos_fraction(train_dataset, max_samples=500)
    print(f'Estimated positive pixel fraction in train masks: {pos_frac:.6f}')
    if pos_frac <= 0:
        pos_weight = None
    else:
        neg_frac = 1.0 - pos_frac
        pos_weight_val = max(1.0, neg_frac / max(pos_frac, 1e-6))
        pos_weight = torch.tensor(pos_weight_val, dtype=torch.float32).to(device)
        print(f'Using BCE pos_weight = {pos_weight_val:.4f}')

    model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=LR)

    base_dir = get_checkpoint_base_dir()
    checkpoint_dir = base_dir / 'checkpoints'
    metrics_dir = base_dir / 'metrics'
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    print(f'Checkpoints/metrics dir: {checkpoint_dir.resolve().parent}')

    # best_model.pth normally lives in the repo working dir (so it can be
    # committed/pushed), but that dir is wiped on a Colab runtime reset. Keep
    # a backup next to the checkpoints on Drive and restore from it if the
    # local copy is missing, so a resumed run doesn't end up without one.
    best_model_path = Path('best_model.pth')
    drive_best_model_path = checkpoint_dir.parent / 'best_model.pth'
    if not best_model_path.exists() and drive_best_model_path.exists():
        shutil.copy(drive_best_model_path, best_model_path)
        print(f'Restored best_model.pth from backup: {drive_best_model_path}')

    print("Model Architecture:")
    try:
        summary(model, input_size=(1, 3, IMAGE_SIZE, IMAGE_SIZE))
    except Exception as e:
        print(f'(torchinfo summary skipped: {e})')

    train_losses, val_losses, val_dices, val_ious = [], [], [], []
    best_val_loss = float('inf')
    start_epoch = 0

    # Resume from the last epoch's checkpoint (e.g. after a Colab disconnect).
    # Set RESUME=0 to force a fresh run even if a checkpoint exists.
    latest_ckpt_path = checkpoint_dir / 'latest.pth'
    resume = os.environ.get('RESUME', '1') != '0'
    if resume and latest_ckpt_path.exists():
        ckpt = torch.load(latest_ckpt_path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        best_val_loss = ckpt.get('best_val_loss', best_val_loss)
        train_losses = ckpt.get('train_losses', [])
        val_losses = ckpt.get('val_losses', [])
        val_dices = ckpt.get('val_dices', [])
        val_ious = ckpt.get('val_ious', [])
        print(f'Resumed from {latest_ckpt_path}: starting at epoch {start_epoch + 1}/{MAX_EPOCHS} '
              f'(best_val_loss so far: {best_val_loss:.6f})')

    for epoch in range(start_epoch, MAX_EPOCHS):
        model.train()
        epoch_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{MAX_EPOCHS}')

        for images, masks in pbar:
            images, masks = images.to(device), masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})

        avg_train_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        model.eval()
        val_loss = 0
        val_dice = 0
        val_iou = 0

        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                val_dice += dice_coefficient(outputs, masks).item()
                val_iou += iou_score(outputs, masks).item()

        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        avg_val_iou = val_iou / len(val_loader)

        val_losses.append(avg_val_loss)
        val_dices.append(avg_val_dice)
        val_ious.append(avg_val_iou)

        print(
            f'Epoch {epoch + 1}: Train Loss: {avg_train_loss:.6f}, Val Loss: {avg_val_loss:.6f}, '
            f'Dice: {avg_val_dice:.6f}, IoU: {avg_val_iou:.6f}')

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': best_val_loss,
            }, str(best_model_path))
            shutil.copy(best_model_path, drive_best_model_path)
            print(f'Best model saved to: best_model.pth (epoch {epoch + 1})')

        if (epoch + 1) % 20 == 0:
            ckpt_path = checkpoint_dir / f'checkpoint_epoch_{epoch + 1}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': avg_val_loss,
            }, str(ckpt_path))
            print(f'Checkpoint saved to: {ckpt_path}')

        # Saved every epoch so training can resume after an interruption (e.g. Colab disconnect).
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_loss': best_val_loss,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_dices': val_dices,
            'val_ious': val_ious,
        }, str(latest_ckpt_path))

    # Final loss / metric curves (required by navodila)
    plt.figure(figsize=(12, 4))
    plt.subplot(1, 3, 1)
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss')

    plt.subplot(1, 3, 2)
    plt.plot(val_dices, label='Dice Coefficient')
    plt.xlabel('Epoch')
    plt.ylabel('Dice')
    plt.legend()
    plt.title('Validation Dice Coefficient')

    plt.subplot(1, 3, 3)
    plt.plot(val_ious, label='IoU Score')
    plt.xlabel('Epoch')
    plt.ylabel('IoU')
    plt.legend()
    plt.title('Validation IoU Score')

    plt.tight_layout()
    final_metrics_path = metrics_dir / 'training_metrics_final.png'
    plt.savefig(str(final_metrics_path))
    print(f'Final metrics figure saved to: {final_metrics_path}')
    plt.close()

    history = {
        'train_loss': train_losses,
        'val_loss': val_losses,
        'val_dice': val_dices,
        'val_iou': val_ious,
    }
    (metrics_dir / 'history.json').write_text(json.dumps(history))

    return model, train_losses, val_losses, val_dices, val_ious


def test_model(model_path='best_model.pth'):
    """Final evaluation on the held-out test set (>=1000 images, per navodila)."""
    test_dataset = TextDataset('out_dataset/test')
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0, pin_memory=False)

    model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    all_dices = []
    all_ious = []

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc='Testing'):
            images, masks = images.to(device), masks.to(device)
            outputs = model(images)

            for i in range(outputs.shape[0]):
                dice = dice_coefficient(outputs[i:i + 1], masks[i:i + 1]).item()
                iou = iou_score(outputs[i:i + 1], masks[i:i + 1]).item()
                all_dices.append(dice)
                all_ious.append(iou)

    avg_dice = float(np.mean(all_dices))
    std_dice = float(np.std(all_dices))
    avg_iou = float(np.mean(all_ious))
    std_iou = float(np.std(all_ious))

    print(f'\nTest Results on {len(test_dataset)} images:')
    print(f'Dice Coefficient: {avg_dice:.4f} +/- {std_dice:.4f}')
    print(f'IoU Score: {avg_iou:.4f} +/- {std_iou:.4f}')

    results = {
        'dice_mean': avg_dice,
        'dice_std': std_dice,
        'iou_mean': avg_iou,
        'iou_std': std_iou,
        'num_samples': len(test_dataset),
    }

    with open('test_results.json', 'w') as f:
        json.dump(results, f, indent=4)

    return all_dices, all_ious


def visualize_predictions(num_samples=3, model_path='best_model.pth'):
    """Qualitative preview on samples from the synthetic test set."""
    test_dataset = TextDataset('out_dataset/test')
    indices = random.sample(range(len(test_dataset)), num_samples)

    model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    fig, axes = plt.subplots(num_samples, 4, figsize=(16, 4 * num_samples))

    for idx, sample_idx in enumerate(indices):
        image, mask = test_dataset[sample_idx]

        with torch.no_grad():
            pred = model(image.unsqueeze(0).to(device))
            pred_mask = (torch.sigmoid(pred) > PRED_THRESHOLD).cpu().squeeze().numpy()

        image_np = image.permute(1, 2, 0).numpy()
        mask_np = mask.squeeze().numpy()

        axes[idx, 0].imshow(image_np)
        axes[idx, 0].set_title('Input Image')
        axes[idx, 0].axis('off')

        axes[idx, 1].imshow(mask_np, cmap='gray')
        axes[idx, 1].set_title('Ground Truth Mask')
        axes[idx, 1].axis('off')

        axes[idx, 2].imshow(pred_mask, cmap='gray')
        axes[idx, 2].set_title('Predicted Mask')
        axes[idx, 2].axis('off')

        overlay = image_np.copy()
        overlay[pred_mask == 1] = [1, 0, 0]
        axes[idx, 3].imshow(overlay)
        axes[idx, 3].set_title('Overlay (Red=Predicted)')
        axes[idx, 3].axis('off')

    plt.tight_layout()
    plt.savefig('predictions_visualization.png', dpi=150, bbox_inches='tight')
    plt.show()


def visualize_real_photos(photo_paths, model_path='best_model.pth', out_path='real_photos_predictions.png'):
    """Run the trained model on real (non-synthetic) photos containing text.

    navodila require showing results on three chosen photos with text, e.g.:
        visualize_real_photos(['photo1.jpg', 'photo2.jpg', 'photo3.jpg'])
    """
    assert len(photo_paths) == 3, "Provide exactly 3 photo paths"

    model = UNetLite(in_channels=3, out_channels=1, base_filters=32).to(device)
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    fig, axes = plt.subplots(3, 3, figsize=(12, 12))

    for idx, path in enumerate(photo_paths):
        img = cv2.imread(str(path))
        if img is None:
            raise FileNotFoundError(f'Could not read photo: {path}')
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
        img_norm = img.astype(np.float32) / 255.0
        x = torch.from_numpy(img_norm).permute(2, 0, 1).unsqueeze(0).float().to(device)

        with torch.no_grad():
            pred = model(x)
            pred_mask = (torch.sigmoid(pred) > PRED_THRESHOLD).cpu().squeeze().numpy()

        overlay = img_norm.copy()
        overlay[pred_mask == 1] = [1, 0, 0]

        axes[idx, 0].imshow(img_norm)
        axes[idx, 0].set_title('Vhodna fotografija')
        axes[idx, 0].axis('off')

        axes[idx, 1].imshow(pred_mask, cmap='gray')
        axes[idx, 1].set_title('Napovedana maska')
        axes[idx, 1].axis('off')

        axes[idx, 2].imshow(overlay)
        axes[idx, 2].set_title('Prekrivanje (rdece=besedilo)')
        axes[idx, 2].axis('off')

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f'Saved to {out_path}')


def main():
    print("Starting training...")
    train_model()

    print("\nTesting best model...")
    test_model()

    print("\nVisualizing predictions on synthetic test samples...")
    visualize_predictions()


if __name__ == '__main__':
    main()
