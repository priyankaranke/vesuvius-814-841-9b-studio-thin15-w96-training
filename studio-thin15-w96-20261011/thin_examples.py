"""Contact sheet of original vs thinned training labels on their CT, for review.

Each row is one training dataset: the 512 px CT tile with the most ink (mean of the 16 model planes), then the
original ink outline, then the thinned label (kept ink core in red, removed edge in yellow, background in blue).

  python thin_examples.py out.png ID [ID ...] [--crop 320]
"""
import argparse, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'donor-studio-resunet-scratch-20260926'))
from studio_env import localize  # noqa: E402
import json  # noqa: E402

DOC = json.loads((HERE.parent / 'donor-studio-resunet-scratch-20260926/data.json').read_text())


def panels(row, crop):
    f = localize(row['folder']); tiles = np.load(f / 'tiles.npy'); ct = np.load(f / 'ct-tiles.npy', mmap_mode='r')
    state = np.load(f / 'labels.npy', mmap_mode='r'); thin = np.load(f / 'labels-thin15.npy', mmap_mode='r')
    best = None
    for k, (y, x) in enumerate(tiles):
        s = np.asarray(state[y:y + 512, x:x + 512])
        if s.shape != (512, 512): continue
        # densest crop-sized window of supervised ink with some background around it
        ink = ndi.uniform_filter((s == 2).astype(np.float32), crop, mode='constant')
        bg = ndi.uniform_filter((s == 1).astype(np.float32), crop, mode='constant')
        score = np.where(bg > .1, ink, 0); i = np.unravel_index(np.argmax(score), score.shape)
        if best is None or score[i] > best[0]: best = (score[i], k, i)
    _, k, (cy, cx) = best; y, x = tiles[k]
    y0 = int(np.clip(cy - crop // 2, 0, 512 - crop)); x0 = int(np.clip(cx - crop // 2, 0, 512 - crop))
    img = np.asarray(ct[k][y0:y0 + crop, x0:x0 + crop]).astype(np.float32).mean(-1)
    lo, hi = np.percentile(img, [1, 99.5]); g = np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)
    s = np.asarray(state[y + y0:y + y0 + crop, x + x0:x + x0 + crop]); t = np.asarray(thin[y + y0:y + y0 + crop, x + x0:x + x0 + crop])
    gray = np.stack([g] * 3, -1)

    def tint(base, mask, color, a):
        base = base.copy(); base[mask] = base[mask] * (1 - a) + np.array(color) * a; return base
    edge = (s == 2) & ~ndi.binary_erosion(s == 2, np.ones((3, 3), bool))
    a = tint(tint(gray, s == 1, (0.2, 0.45, 1), .25), s == 2, (1, 0.1, 0.1), .45)
    b = tint(tint(tint(gray, (s == 1), (0.2, 0.45, 1), .25), t == 2, (1, 0.1, 0.1), .45), (s == 2) & (t != 2), (1, .9, 0), .7)
    c = tint(tint(gray, t == 2, (1, 0.1, 0.1), .25), edge, (1, .9, 0), 1)
    removed = 1 - (t == 2).sum() / max(1, (s == 2).sum())
    return [gray, a, b, c], f"{row['id']}  tile {int(y)},{int(x)}+{y0},{x0}  ink px {int((s == 2).sum())} -> {int((t == 2).sum())} ({removed:.1%} removed)"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('ids', nargs='+'); ap.add_argument('--crop', type=int, default=320)
    a = ap.parse_args(); rows = {r['id']: r for r in DOC['segments']}
    titles = ['CT (mean of 16 planes)', 'original: ink red, background blue', 'thinned: core red, removed yellow', 'thinned core + original edge line']
    scale = 2 if a.crop <= 320 else 1; P = a.crop * scale; pad = 8; head = 22
    sheet = Image.new('RGB', (4 * P + 5 * pad, len(a.ids) * (P + 2 * head) + head + pad), 'white'); d = ImageDraw.Draw(sheet)
    for j, t in enumerate(titles): d.text((pad + j * (P + pad), 4), t, fill='black')
    for i, ident in enumerate(a.ids):
        ims, caption = panels(rows[ident], a.crop); top = head + i * (P + 2 * head)
        d.text((pad, top + 4), caption, fill='black')
        for j, im in enumerate(ims):
            tile = Image.fromarray((im * 255).astype(np.uint8)).resize((P, P), Image.NEAREST)
            sheet.paste(tile, (pad + j * (P + pad), top + head))
    sheet.save(a.out); print('WROTE', a.out, sheet.size)


if __name__ == '__main__':
    main()
