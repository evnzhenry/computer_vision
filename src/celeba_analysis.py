import os
import json
from typing import List, Dict

import cv2
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from tqdm import tqdm


def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def load_celeba_metadata(root: str) -> Dict[str, pd.DataFrame]:
    attrs_path = os.path.join(root, 'list_attr_celeba.csv')
    parts_path = os.path.join(root, 'list_eval_partition.csv')
    lms_path = os.path.join(root, 'list_landmarks_align_celeba.csv')
    bbox_path = os.path.join(root, 'list_bbox_celeba.csv')

    attrs = pd.read_csv(attrs_path)
    parts = pd.read_csv(parts_path)
    lms = pd.read_csv(lms_path)
    bbox = pd.read_csv(bbox_path)

    # Normalize types
    attrs.columns = [c.strip() for c in attrs.columns]
    parts.columns = [c.strip() for c in parts.columns]
    lms.columns = [c.strip() for c in lms.columns]
    bbox.columns = [c.strip() for c in bbox.columns]

    # Merge into a single frame by image_id
    df = attrs.merge(parts, on='image_id', how='left')
    df = df.merge(lms, on='image_id', how='left')
    df = df.merge(bbox, on='image_id', how='left', suffixes=(None, '_bbox'))

    # Convert attributes from {-1, 1} to {0, 1}
    attr_cols = [c for c in attrs.columns if c != 'image_id']
    for c in attr_cols:
        df[c] = (df[c] == 1).astype(int)

    return {
        'attrs': attrs,
        'parts': parts,
        'lms': lms,
        'bbox': bbox,
        'df': df,
        'attr_cols': attr_cols,
    }


def summarize(df: pd.DataFrame, attr_cols: List[str]) -> Dict:
    n_images = int(df.shape[0])
    prevalence = df[attr_cols].mean().sort_values(ascending=False)
    # Partition mapping: 0=train, 1=val, 2=test
    split_map = {0: 'train', 1: 'val', 2: 'test'}
    split_counts = df['partition'].map(split_map).value_counts().to_dict()
    # Correlation on 0/1 attributes
    corr = df[attr_cols].corr()
    return {
        'n_images': n_images,
        'prevalence': prevalence,
        'split_counts': split_counts,
        'corr': corr,
    }


def plot_prevalence(prevalence: pd.Series, out_path: str, top_k: int = 12):
    plt.figure(figsize=(12, 6))
    sns.barplot(x=prevalence.head(top_k).index, y=prevalence.head(top_k).values, color='#4C78A8')
    plt.xticks(rotation=45, ha='right')
    plt.ylabel('Prevalence (fraction of images)')
    plt.title(f'CelebA Attribute Prevalence (Top {top_k})')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_correlation(corr: pd.DataFrame, out_path: str, vmax: float = 1.0):
    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, cmap='coolwarm', vmin=-vmax, vmax=vmax)
    plt.title('CelebA Attribute Correlation')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def grid_samples(img_root: str, df: pd.DataFrame, attr: str, out_path: str, n: int = 16):
    pos = df[df[attr] == 1].sample(min(n, (df[attr] == 1).sum()), random_state=42)
    imgs = []
    for _, row in pos.iterrows():
        img_path = os.path.join(img_root, row['image_id'])
        if not os.path.exists(img_path):
            continue
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgs.append(img)
        if len(imgs) >= n:
            break

    if not imgs:
        return

    rows = int(np.sqrt(n))
    cols = int(np.ceil(n / rows))
    h, w = 128, 128
    canvas = np.ones((rows * h, cols * w, 3), dtype=np.uint8) * 255
    i = 0
    for r in range(rows):
        for c in range(cols):
            if i >= len(imgs):
                break
            thumb = cv2.resize(imgs[i], (w, h))
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = thumb
            i += 1

    plt.figure(figsize=(cols * 2.5, rows * 2.5))
    plt.imshow(canvas)
    plt.axis('off')
    plt.title(f'Samples: {attr}=1')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def overlay_bbox_and_landmarks(img_root: str, df: pd.DataFrame, out_path: str, n: int = 8):
    # pick first n images with bbox and landmarks present
    subset = df.head(2000)  # safety cap
    picked = []
    for _, row in subset.iterrows():
        img_path = os.path.join(img_root, row['image_id'])
        if not os.path.exists(img_path):
            continue
        picked.append(row)
        if len(picked) >= n:
            break

    if not picked:
        return

    rows = int(np.sqrt(n))
    cols = int(np.ceil(n / rows))
    h, w = 160, 160
    canvas = np.ones((rows * h, cols * w, 3), dtype=np.uint8) * 255

    for i, row in enumerate(picked):
        img_path = os.path.join(img_root, row['image_id'])
        img = cv2.imread(img_path)
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ih, iw = img.shape[:2]

        # Draw bbox if present
        try:
            x, y, bw, bh = int(row['x_1']), int(row['y_1']), int(row['width']), int(row['height'])
            cv2.rectangle(img, (x, y), (x + bw, y + bh), (255, 0, 0), 2)
        except Exception:
            pass

        # Draw landmarks if present
        try:
            pts = [
                (int(row['lefteye_x']), int(row['lefteye_y'])),
                (int(row['righteye_x']), int(row['righteye_y'])),
                (int(row['nose_x']), int(row['nose_y'])),
                (int(row['leftmouth_x']), int(row['leftmouth_y'])),
                (int(row['rightmouth_x']), int(row['rightmouth_y'])),
            ]
            for (px, py) in pts:
                cv2.circle(img, (px, py), 2, (0, 255, 0), -1)
        except Exception:
            pass

        r = i // cols
        c = i % cols
        thumb = cv2.resize(img, (w, h))
        canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = thumb

    plt.figure(figsize=(cols * 2.8, rows * 2.8))
    plt.imshow(canvas)
    plt.axis('off')
    plt.title('CelebA: BBoxes and Landmarks (samples)')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def main():
    sns.set_theme(style='whitegrid')

    proj_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    data_root = os.path.join(proj_root, 'data', 'archive')
    img_root = os.path.join(data_root, 'img_align_celeba')

    out_root = os.path.join(proj_root, 'outputs', 'celeba_analysis')
    fig_root = os.path.join(out_root, 'figures')
    ensure_dir(fig_root)

    pres_assets_root = os.path.join(proj_root, 'presentation', 'assets', 'celeba')
    ensure_dir(pres_assets_root)

    meta = load_celeba_metadata(data_root)
    df = meta['df']
    attr_cols = meta['attr_cols']

    summ = summarize(df, attr_cols)

    # Figures
    fig_prevalence = os.path.join(fig_root, 'attr_prevalence_top12.png')
    fig_corr = os.path.join(fig_root, 'attr_correlation.png')
    plot_prevalence(summ['prevalence'], fig_prevalence, top_k=12)
    plot_correlation(summ['corr'], fig_corr)

    # Sample grids for selected attributes
    sample_attrs = ['Smiling', 'Male', 'Young']
    sample_paths = {}
    for a in sample_attrs:
        outp = os.path.join(fig_root, f'samples_{a.lower()}.png')
        grid_samples(img_root, df, a, outp, n=16)
        if os.path.exists(outp):
            sample_paths[a] = outp

    # Overlays
    fig_overlays = os.path.join(fig_root, 'bbox_landmarks_samples.png')
    overlay_bbox_and_landmarks(img_root, df, fig_overlays, n=12)

    # Copy a subset to presentation assets
    copy_items = [fig_prevalence, fig_corr, fig_overlays]
    copy_items += list(sample_paths.values())
    rels = []
    for src in copy_items:
        if not os.path.exists(src):
            continue
        dst = os.path.join(pres_assets_root, os.path.basename(src))
        # Copy
        with open(src, 'rb') as fsrc, open(dst, 'wb') as fdst:
            fdst.write(fsrc.read())
        # rel path from presentation root
        rel = os.path.relpath(dst, os.path.join(proj_root, 'presentation')).replace('\\', '/').replace('\\', '/')
        rels.append(rel)

    # Manifest for slides
    manifest = {
        'summary': {
            'n_images': summ['n_images'],
            'splits': summ['split_counts'],
            'top_attributes': [
                {'name': k, 'prevalence': float(v)} for k, v in summ['prevalence'].head(5).items()
            ]
        },
        'figures': {
            'prevalence_top12': os.path.join('assets', 'celeba', os.path.basename(fig_prevalence)).replace('\\', '/'),
            'correlation': os.path.join('assets', 'celeba', os.path.basename(fig_corr)).replace('\\', '/'),
            'bbox_landmarks': os.path.join('assets', 'celeba', os.path.basename(fig_overlays)).replace('\\', '/'),
            'samples': {
                k: os.path.join('assets', 'celeba', os.path.basename(v)).replace('\\', '/') for k, v in sample_paths.items()
            }
        }
    }
    with open(os.path.join(proj_root, 'presentation', 'assets', 'celeba_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)

    # Save machine-readable summary too
    with open(os.path.join(proj_root, 'reports', 'celeba_summary.json'), 'w', encoding='utf-8') as f:
        json.dump({
            'n_images': summ['n_images'],
            'split_counts': summ['split_counts'],
            'prevalence_top12': {k: float(v) for k, v in summ['prevalence'].head(12).items()}
        }, f, indent=2)

    print('CelebA analysis complete:')
    print('- Figures saved to', fig_root)
    print('- Slide assets prepared at presentation/assets/celeba')


if __name__ == '__main__':
    main()