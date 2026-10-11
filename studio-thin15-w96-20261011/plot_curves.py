"""Training and holdout curves of this run (and the Studio run's holdout AP for reference) as one PNG.

  python plot_curves.py training.jsonl loss-curves.png   # needs matplotlib (not part of the training environment)
"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SURFACE, INK, MUTED, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
S1, S2, S3 = '#2a78d6', '#eb6834', '#1baf7a'          # categorical slots 1-3 (validated all-pairs)
REF = Path(__file__).resolve().parent.parent / 'donor-studio-resunet-scratch-20260926/reference/training-20260926.jsonl'


def rows(path):
    out = [json.loads(l) for l in Path(path).read_text().splitlines()]
    return [r for r in out if 'loss' in r], [r for r in out if 'validation' in r]


def main():
    train, val = rows(sys.argv[1]); _, ref = rows(REF)
    per_epoch = json.loads((Path(__file__).resolve().parent / 'config.json').read_text())['updates_per_epoch']
    step = np.array([r['step'] for r in train]); loss = np.array([r['loss'] for r in train])
    k = 500; smooth = np.convolve(loss, np.ones(k) / k, mode='valid')
    plt.rcParams.update({'font.size': 10, 'axes.edgecolor': GRID, 'axes.labelcolor': MUTED, 'xtick.color': MUTED,
                         'ytick.color': MUTED, 'text.color': INK, 'axes.titlesize': 11, 'axes.titleweight': 'bold'})
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), facecolor=SURFACE)
    for ax in (a, b):
        ax.set_facecolor(SURFACE); ax.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)
        for s in ('top', 'right'): ax.spines[s].set_visible(False)
    a.plot(step[k - 1:] / per_epoch, smooth, color=S1, lw=2, label='training loss (mean of 500 updates)')
    ve = [v['epoch'] for v in val]
    a.plot(ve, [v['validation']['loss'] for v in val], color=S2, lw=2, marker='o', ms=8, mec=SURFACE, mew=2,
           label='holdout loss (central 64 px)')
    a.set_title('Loss'); a.set_xlabel('epoch'); a.set_ylabel('masked 0.5 BCE + 0.5 Dice'); a.legend(frameon=False, loc='upper right')
    b.plot(ve, [v['validation']['ap'] for v in val], color=S1, lw=2, marker='o', ms=8, mec=SURFACE, mew=2, label='this run, original labels')
    b.plot(ve, [v['validation']['thin']['ap'] for v in val], color=S2, lw=2, marker='o', ms=8, mec=SURFACE, mew=2, label='this run, thinned labels')
    b.plot([v['epoch'] for v in ref], [v['validation']['ap'] for v in ref], color=S3, lw=2, marker='o', ms=8, mec=SURFACE, mew=2,
           label='Studio run (128 px, 10-epoch plan), original labels')
    b.set_title('Holdout average precision (central 32 px)'); b.set_xlabel('epoch'); b.set_ylabel('AP'); b.legend(frameon=False, loc='lower right')
    for ax in (a, b): ax.set_xlim(0, max(5, max(ve, default=5)) + .2)
    b.set_xlim(.5, 9.5)
    fig.tight_layout(); fig.savefig(sys.argv[2], dpi=150, facecolor=SURFACE); print('WROTE', sys.argv[2])


if __name__ == '__main__':
    main()
