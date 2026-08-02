"""
Synthetic text-on-image dataset generator

Creates pairs of input images (256x256 RGB) and target masks (256x256 single-channel)
showing where text is located. Uses source photos for backgrounds and for text texture.

If no source photos are provided, the script generates a few sample photos so it can run
without downloading DIV2K.

Usage (examples):
  python generate_dataset.py --out_dir out --num_train 100 --num_test 20
  python generate_dataset.py --bg_dir path_to_DIV2K_train --tex_dir path_to_DIV2K_valid --out_dir out --num_train 500 --num_test 100

Outputs:
  out/train/images/  (PNG RGB 256x256)
  out/train/masks/   (PNG grayscale 256x256)
  out/val/images/    (used for validation during training)
  out/val/masks/
  out/test/images/   (held out, used only for final evaluation)
  out/test/masks/
  out/report.html    (sample preview)

Requirements: opencv-python, pillow, numpy
"""
import os
import random
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import cv2


# ----------------- Utilities -----------------

def list_images(folder):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tiff"}
    if not folder:
        return []
    p = Path(folder)
    if not p.exists():
        return []
    return [str(f) for f in p.rglob("*") if f.suffix.lower() in exts]


def ensure_dir(p):
    Path(p).mkdir(parents=True, exist_ok=True)


def load_image_cv2(path):
    im = cv2.imread(path, cv2.IMREAD_COLOR)
    if im is None:
        raise RuntimeError(f"Could not read image: {path}")
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    return im


def pil_to_cv(pil):
    return np.array(pil)


def cv_to_pil(img):
    return Image.fromarray(img)


# ----------------- Text / mask creation -----------------

def random_text(min_words=1, max_words=6, min_len=3, max_len=12):
    parts = []
    for _ in range(random.randint(min_words, max_words)):
        l = random.randint(min_len, max_len)
        s = ''.join(random.choice('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789') for _ in range(l))
        parts.append(s)
    # Insert random spaces
    return ' '.join(parts)


def find_system_fonts():
    """Cross-platform TTF/OTF discovery (Windows, Linux/Colab, macOS).

    Uses matplotlib's font manager, which also always ships DejaVu Sans
    (regular/bold/oblique) inside the matplotlib package itself, so at
    least one usable family is guaranteed even on a bare Colab VM.
    """
    fonts = set()
    try:
        import matplotlib.font_manager as fm
        fonts.update(fm.findSystemFonts(fontext='ttf'))
        # matplotlib always bundles DejaVu fonts alongside its own data
        mpl_data = Path(fm.get_data_path()) / 'fonts' / 'ttf'
        if mpl_data.exists():
            fonts.update(str(f) for f in mpl_data.glob('*.ttf'))
    except Exception:
        pass

    # Extra sweep of common OS font folders (harmless if they don't exist)
    for fonts_dir in ("C:/Windows/Fonts", "/usr/share/fonts", "/usr/local/share/fonts",
                       str(Path.home() / ".fonts")):
        p = Path(fonts_dir)
        if p.exists():
            fonts.update(str(f) for f in p.rglob("*") if f.suffix.lower() in ('.ttf', '.otf'))

    return sorted(fonts)


def pick_font(fonts, size):
    if fonts:
        try:
            return ImageFont.truetype(random.choice(fonts), size=size)
        except Exception:
            pass
    return ImageFont.load_default()


# ----------------- Core generator -----------------

def generate_sample(bg_im, tex_im, out_size=256, working_size=512, augment=True, fonts=None):
    """
    bg_im, tex_im: numpy arrays RGB HxW
    working_size: size to generate before augmentation (e.g., 512)
    returns: image (RGB uint8 256x256), mask (float32 256x256)
    """
    Hbg, Wbg = bg_im.shape[:2]
    Ht, Wt = tex_im.shape[:2]

    # Ensure source images are at least working_size; if smaller, resize preserving aspect
    def ensure_min(img, size):
        h, w = img.shape[:2]
        if h >= size and w >= size:
            return img
        scale = max(size / h, size / w)
        new = cv2.resize(img, (int(w*scale)+1, int(h*scale)+1), interpolation=cv2.INTER_CUBIC)
        return new

    bg = ensure_min(bg_im, working_size)
    tex = ensure_min(tex_im, working_size)

    # Random crop working_size
    hbg, wbg = bg.shape[:2]
    x = random.randint(0, wbg - working_size)
    y = random.randint(0, hbg - working_size)
    bg_patch = bg[y:y+working_size, x:x+working_size].astype(np.float32)

    htx, wtx = tex.shape[:2]
    x2 = random.randint(0, wtx - working_size)
    y2 = random.randint(0, htx - working_size)
    tex_patch = tex[y2:y2+working_size, x2:x2+working_size].astype(np.float32)

    # Create mask via PIL to get anti-aliased text
    mask_img = Image.new('L', (working_size, working_size), 0)
    draw = ImageDraw.Draw(mask_img)

    # Choose random font size and font
    # Create a single-line text that fills most of the image width and is bold
    # helper: robust text size retrieval compatible with multiple Pillow versions
    def _get_text_size(draw_obj, txt, fnt):
        if hasattr(draw_obj, 'textbbox'):
            bbox = draw_obj.textbbox((0, 0), txt, font=fnt)
            return bbox[2] - bbox[0], bbox[3] - bbox[1]
        if hasattr(draw_obj, 'textsize'):
            return draw_obj.textsize(txt, font=fnt)
        if hasattr(fnt, 'getsize'):
            return fnt.getsize(txt)
        approx_h = getattr(fnt, 'size', int(working_size * 0.08))
        return max(10, len(txt) * approx_h // 2), approx_h

    # Random font size, chosen independently of text content/length
    font_size = random.randint(int(working_size * 0.06), int(working_size * 0.22))
    font = pick_font(fonts, font_size)

    # Random text content/length
    text = random_text(min_words=1, max_words=6, min_len=3, max_len=12)
    w, h = _get_text_size(draw, text, font)

    # Trim words if the text would be wildly wider than the canvas
    while w > working_size * 1.3 and ' ' in text:
        text = text.rsplit(' ', 1)[0]
        w, h = _get_text_size(draw, text, font)

    # Random position (not always centered); allow slight off-canvas placement
    # so text also appears cropped at edges, like in real photos
    pos_x = random.randint(-w // 4, max(0, working_size - w) + w // 4)
    pos_y = random.randint(-h // 4, max(0, working_size - h) + h // 4)

    # Random stroke thickness, independent of font size (0 = regular weight)
    stroke_w = random.randint(0, max(1, int(font_size * 0.15)))
    try:
        # Pillow supports stroke parameters; use them to make text bold/filled
        draw.text((pos_x, pos_y), text, fill=255, font=font, stroke_width=stroke_w, stroke_fill=255)
    except TypeError:
        # Fallback: draw multiple times with small offsets to simulate bold
        offsets = [(0,0), (1,0), (-1,0), (0,1), (0,-1)]
        for dx,dy in offsets:
            draw.text((pos_x+dx, pos_y+dy), text, fill=255, font=font)

    # Optionally blur mask a bit to simulate softer edges
    if random.random() < 0.6:
        mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3,1.2)))

    mask = np.array(mask_img).astype(np.float32) / 255.0  # shape HxW
    mask = np.clip(mask, 0.0, 1.0)
    mask_3 = mask[:, :, None]

    # Compose textured text onto bg patch
    # I = (1 - M) * B + M * F
    composed = (1.0 - mask_3) * bg_patch + mask_3 * tex_patch
    composed = np.clip(composed, 0, 255).astype(np.uint8)

    # Augmentations on working size
    if augment:
        composed, mask = augment_pair(composed, mask)

    # Crop center 256x256 from working_size
    start = (working_size - out_size)//2
    end = start + out_size
    cropped_img = composed[start:end, start:end]
    cropped_mask = mask[start:end, start:end]

    return cropped_img, cropped_mask


# ----------------- Augmentations -----------------

def augment_pair(img, mask):
    # img: uint8 HxWx3, mask: float HxW
    H, W = img.shape[:2]

    # Random flip
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
        mask = np.fliplr(mask)
    if random.random() < 0.25:
        img = cv2.flip(img, 0)
        mask = np.flipud(mask)

    # Random rotation and scaling around center
    angle = random.uniform(-20, 20)
    scale = random.uniform(0.9, 1.1)
    center = (W/2.0, H/2.0)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    img = cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    # warp mask with linear interpolation to keep soft edges
    mask = cv2.warpAffine(mask, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Small random perspective perturbation
    if random.random() < 0.3:
        margin = int(min(H,W) * 0.06)
        pts1 = np.float32([[0,0],[W,0],[0,H],[W,H]])
        pts2 = pts1 + np.random.randint(-margin, margin+1, pts1.shape).astype(np.float32)
        mat = cv2.getPerspectiveTransform(pts1, pts2)
        img = cv2.warpPerspective(img, mat, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpPerspective(mask, mat, (W,H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    # Color jitter on image only (brightness/contrast)
    if random.random() < 0.7:
        alpha = random.uniform(0.8, 1.2)
        beta = random.uniform(-20, 20)
        img = np.clip(img * alpha + beta, 0, 255).astype(np.uint8)

    return img, mask


# ----------------- Main flow -----------------

def generate_dataset(bg_list, tex_list, out_dir, num_train=1024, num_val=256, num_test=1000, sample_mode=False):
    random.seed(42)
    np.random.seed(42)

    fonts = find_system_fonts()

    out_dir = Path(out_dir)
    dirs = {}
    for split in ('train', 'val', 'test'):
        dirs[split] = (out_dir / split / 'images', out_dir / split / 'masks')
        for d in dirs[split]:
            ensure_dir(d)

    def sample_and_save(idx, mode):
        bg_path = random.choice(bg_list)
        tex_path = random.choice(tex_list)
        bg = load_image_cv2(bg_path)
        tex = load_image_cv2(tex_path)
        img, mask = generate_sample(bg, tex, out_size=256, working_size=512, augment=True, fonts=fonts)

        img_dir, mask_dir = dirs[mode]
        img_p = img_dir / f'image_{idx:06d}.png'
        mask_p = mask_dir / f'mask_{idx:06d}.png'

        # Save image and mask (mask scaled to 0-255)
        Image.fromarray(img).save(str(img_p))
        Image.fromarray((mask*255).astype(np.uint8)).save(str(mask_p))

    counts = {'train': num_train, 'val': num_val, 'test': num_test}
    for split, n in counts.items():
        for i in range(n):
            sample_and_save(i+1, split)

    # Create simple HTML report with a few examples
    create_report(out_dir, dirs['train'][0], dirs['train'][1])


def create_report(out_dir, img_dir, mask_dir, n=6):
    imgs = sorted([p for p in Path(img_dir).glob('*.png')])[:n]
    masks = sorted([p for p in Path(mask_dir).glob('*.png')])[:n]
    html_lines = ['<html><head><meta charset="utf-8"><title>Dataset report</title></head><body>']
    html_lines.append('<h1>Synthetic dataset report</h1>')
    html_lines.append(f'<p>Generated images: {len(list(Path(img_dir).glob("*.png")))} (images in {img_dir})</p>')
    html_lines.append('<table><tr><th>Image</th><th>Mask</th><th>Overlay</th></tr>')
    for im_p, m_p in zip(imgs, masks):
        im = Image.open(im_p).convert('RGBA')
        m = Image.open(m_p).convert('L')
        # create overlay by tinting mask red
        overlay = Image.new('RGBA', im.size, (0,0,0,0))
        mask_col = Image.new('RGBA', im.size, (255,0,0,120))
        overlay.paste(mask_col, (0,0), m)
        composite = Image.alpha_composite(im, overlay)
        # save small versions
        thumb_dir = out_dir / 'report_thumbs'
        ensure_dir(thumb_dir)
        im.save(thumb_dir / f'{im_p.name}')
        m.save(thumb_dir / f'{m_p.name}')
        composite.convert('RGB').save(thumb_dir / f'overlay_{im_p.name}')
        html_lines.append(f'<tr><td><img src="report_thumbs/{im_p.name}" width="256"></td><td><img src="report_thumbs/{m_p.name}" width="256"></td><td><img src="report_thumbs/overlay_{im_p.name}" width="256"></td></tr>')
    html_lines.append('</table></body></html>')
    Path(out_dir / 'report.html').write_text('\n'.join(html_lines), encoding='utf-8')


# ----------------- Sample photo generator (if no DIV2K) -----------------

def make_sample_photos(folder, n=6, sizes=None):
    """Create simple sample photos (gradient + shapes) used when no DIV2K images are provided."""
    if sizes is None:
        sizes = [(600,400), (1200,800), (700,900), (900,600)]
    ensure_dir(folder)
    for i in range(n):
        w,h = random.choice(sizes)
        # create gradient + noise
        x = np.linspace(0,1,w)
        y = np.linspace(0,1,h)
        gx = np.tile(x, (h,1))
        gy = np.tile(y[:,None], (1,w))
        r = (gx*255).astype(np.uint8)
        g = (gy*255).astype(np.uint8)
        b = np.clip((r*0.5 + g*0.5 + np.random.randn(h,w)*30), 0, 255).astype(np.uint8)
        img = np.stack([r,g,b], axis=2)
        # add shapes
        for _ in range(random.randint(3,8)):
            cx = random.randint(0,w)
            cy = random.randint(0,h)
            rr = random.randint(20, min(w,h)//3)
            color = [random.randint(0,255) for _ in range(3)]
            cv2.circle(img, (cx,cy), rr, color, -1)
        Image.fromarray(img).save(os.path.join(folder, f'sample_{i:02d}.png'))


# ----------------- Console CLI -----------------

def main():
    import argparse

    # Hardcoded default paths for DIV2K (as requested). If these are not present,
    # the script will still fall back to generating sample_photos.
    parser = argparse.ArgumentParser(description='Synthetic text-on-image dataset generator')
    parser.add_argument('--bg_dir', default='DIV2K_train_HR', help='Folder with background photos (DIV2K train)')
    parser.add_argument('--tex_dir', default='DIV2K_valid_HR', help='Folder with text-texture photos (DIV2K valid)')
    parser.add_argument('--out_dir', default='out_dataset', help='Output folder')
    parser.add_argument('--num_train', type=int, default=1024)
    parser.add_argument('--num_val', type=int, default=256)
    parser.add_argument('--num_test', type=int, default=1000)
    parser.add_argument('--use_sample_photos', dest='use_sample_photos', action='store_true', default=True,
                         help='Fall back to generated sample photos if no DIV2K images are found (default: on)')
    parser.add_argument('--no_sample_photos', dest='use_sample_photos', action='store_false',
                         help='Do not fall back to sample photos; exit with an error instead')
    args = parser.parse_args()

    bg_dir = args.bg_dir
    tex_dir = args.tex_dir
    out_dir = args.out_dir
    num_train = args.num_train
    num_val = args.num_val
    num_test = args.num_test
    use_sample_photos = args.use_sample_photos

    print(f'bg_dir={bg_dir} tex_dir={tex_dir} out_dir={out_dir} '
          f'num_train={num_train} num_val={num_val} num_test={num_test}')

    bg_list = list_images(bg_dir)
    tex_list = list_images(tex_dir if tex_dir else bg_dir)

    if not bg_list or not tex_list:
        if use_sample_photos or (not bg_list):
            sample_dir = Path('sample_photos')
            if not sample_dir.exists() or len(list(sample_dir.glob('*.png'))) < 4:
                print('No source photos found. Generating sample photos in sample_photos/...')
                make_sample_photos(str(sample_dir), n=8)
            bg_list = list_images(str(sample_dir))
            tex_list = list_images(str(sample_dir))
        else:
            print('No source images found in provided directories. Provide DIV2K directories or use --use_sample_photos.')
            sys.exit(1)

    print(f'Using {len(bg_list)} background images and {len(tex_list)} texture images')
    print('Generating dataset... this may take a while depending on numbers')
    generate_dataset(bg_list, tex_list, out_dir, num_train=num_train, num_val=num_val, num_test=num_test)
    print('Done. Check the output folder and report.html')


if __name__ == '__main__':
    main()
