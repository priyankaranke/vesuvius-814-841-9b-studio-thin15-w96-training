"""The Studio run's shared native tiles and coupled augmentation, with a 96 px model window and thinned labels.

Changes from donor-studio-resunet-scratch-20260926/sparse_data.py:
- model window 96 (was 128); the loss uses the central 64 px (was 96), keeping the 16 px edge margin;
- training rows read prepared/<id>/labels-thin15.npy (thin_labels.py) instead of labels.npy;
- the holdout keeps its original labels for the primary metrics and also carries its thinned labels.
Sampling coordinates, the 224 px augmentation context, random offsets and the augmentation code are unchanged, so the
96 px window is centered where the 128 px window was.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'donor-studio-resunet-scratch-20260926'
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(HERE.parent / 'pherc1447-architecture-study-20260906'))
from studio_env import localize  # noqa: E402
from scroll_augment import augment as scroll_shift  # noqa: E402

WINDOW = 96
BORDER = 16                      # loss and contributing-example core: central WINDOW - 2*BORDER = 64 px
METRIC = 32                      # AP / ROC-AUC core: central 32 px, the same holdout pixels as the original run
LABELS = 'labels-thin15.npy'
CORE = slice(BORDER, WINDOW - BORDER)
MCORE = slice((WINDOW - METRIC) // 2, (WINDOW + METRIC) // 2)


def masked_terms(logits, categorical):
    z = logits[..., CORE, CORE].float()
    state = categorical[..., CORE, CORE]
    y = (state == 2).float(); m = (state > 0).float(); axes = (1, 2, 3)
    count = m.sum(axes); active = count > 0
    bce = (m * F.binary_cross_entropy_with_logits(z, y, reduction='none')).sum(axes) / count.clamp_min(1)
    p = z.sigmoid()
    dice = 1 - (2 * (m * p * y).sum(axes) + 1) / ((m * p).sum(axes) + (m * y).sum(axes) + 1)
    return ((bce + dice) * .5 * active).sum(), active.sum()


def augment(raw, state, parameters, augmentation_rng):
    gain, bias, rotation, flip, drop = parameters
    raw = raw.permute(0, 3, 1, 2)[:, None].float()
    state = state[:, None].float()
    gain = torch.as_tensor(gain, device=raw.device, dtype=torch.float32)
    bias = torch.as_tensor(bias, device=raw.device, dtype=torch.float32)
    raw = (raw * gain + bias).clamp_min_(0)
    raw, state = raw.rot90(rotation, [-2, -1]), state.rot90(rotation, [-2, -1])
    if flip:
        raw, state = raw.flip(-1), state.flip(-1)
    if drop is not None:
        raw[:, :, drop] = raw.mean(2)
    # One categorical state plane transports target AND supervision in the same nearest-neighbor warp.
    raw, state = scroll_shift(raw, state, WINDOW, augmentation_rng, 'scroll-shift-v2')
    return raw.clamp_max_(200).mul_(1 / 255).contiguous(), state.contiguous()


def parameters(rng, n=64):
    offsets = rng.integers(0, 129, size=(n, 2))
    gain = rng.uniform(.8, 1.2, (n, 1, 1, 1, 1))
    bias = rng.uniform(-15, 15, (n, 1, 1, 1, 1))
    rotation, flip = int(rng.integers(4)), bool(rng.integers(2))
    drop = int(rng.integers(16)) if rng.random() < .2 else None
    return offsets, (gain, bias, rotation, flip, drop)


class GpuData:
    """All shared measured tiles and categorical tiles resident in GPU memory (34.6 GiB)."""
    def __init__(self, doc):
        self.doc = doc; self.rows = [r for r in doc['segments'] if r['samples']]
        count = sum(r['tiles'] for r in self.rows); required = count * 512 * 512 * 17
        assert required + 36 * 2**30 < torch.cuda.mem_get_info()[0], 'Shared tiles exceed the GPU memory budget'
        self.raw = torch.empty((count, 512, 512, 16), dtype=torch.uint8, device='cuda')
        self.state = torch.empty((count, 512, 512), dtype=torch.uint8, device='cuda')
        h = max((r['shape'][0] + 511) // 512 for r in self.rows); w = max((r['shape'][1] + 511) // 512 for r in self.rows)
        lookup = np.full((len(self.rows), h, w), -1, np.int32)
        self.coords = []; entry_row = np.empty(doc['training_entries'], np.int32); entry_yx = np.empty((doc['training_entries'], 2), np.int32)
        start = 0
        for i, row in enumerate(self.rows):
            path = localize(row['folder']); tiles = np.load(path / 'tiles.npy'); values = np.load(path / 'ct-tiles.npy', mmap_mode='r')
            validation = row['role'] == 'validation'
            labels = np.load(path / ('labels.npy' if validation else LABELS), mmap_mode='r')
            coords = np.load(path / 'coordinates.npy'); self.coords.append(coords)
            for k, (y, x) in enumerate(tiles): lookup[i, y // 512, x // 512] = start + k
            for offset in range(0, len(tiles), 32):
                n = min(32, len(tiles) - offset)
                self.raw[start + offset:start + offset + n].copy_(torch.from_numpy(np.array(values[offset:offset + n], copy=True)))
                self.state[start + offset:start + offset + n].copy_(torch.from_numpy(self.categorical(labels, tiles[offset:offset + n])))
            if validation:
                self.validation_index, self.validation_start = i, start
                self.validation_thin = torch.from_numpy(self.categorical(np.load(path / LABELS, mmap_mode='r'), tiles)).cuda()
            else:
                sl = slice(row['entry_offset'], row['entry_offset'] + row['samples'])
                entry_row[sl] = i; entry_yx[sl] = coords[np.load(path / 'entry-to-patch.npy')]
            start += len(tiles)
            print('GPU_SHARED_TILES', row['id'], start, 'of', count, flush=True)
        self.lookup = torch.from_numpy(lookup).cuda()
        self.entry_row = entry_row; self.entry_yx = entry_yx
        self.shapes = torch.tensor([r['shape'] for r in self.rows], device='cuda')
        self.bytes = required

    @staticmethod
    def categorical(labels, tiles):
        out = np.zeros((len(tiles), 512, 512), np.uint8)
        for j, (y, x) in enumerate(tiles):
            block = labels[y:y + 512, x:x + 512]; out[j, :block.shape[0], :block.shape[1]] = block
        return out

    def crops(self, indices, yx, width, states=None, base=0):
        indices = torch.as_tensor(indices, device='cuda', dtype=torch.long)
        yx = torch.as_tensor(yx, device='cuda', dtype=torch.long)
        ys = yx[:, 0, None] + torch.arange(width, device='cuda'); xs = yx[:, 1, None] + torch.arange(width, device='cuda')
        h, w = self.shapes[indices].unbind(1)
        outside = (ys[:, :, None] < 0) | (ys[:, :, None] >= h[:, None, None]) | (xs[:, None, :] < 0) | (xs[:, None, :] >= w[:, None, None])

        def reflect(a, n):
            a = a % (2 * n[:, None] - 2)
            return torch.where(a < n[:, None], a, 2 * n[:, None] - 2 - a)
        yy = reflect(ys, h); xx = reflect(xs, w)
        tile = self.lookup[indices[:, None, None], yy[:, :, None] // 512, xx[:, None, :] // 512].long()
        # Missing tiles are an implementation error, never an implicit CT fill.
        if bool((tile < 0).any()): raise RuntimeError('Unprepared input context tile')
        raw = self.raw[tile, yy[:, :, None] % 512, xx[:, None, :] % 512]
        states = self.state if states is None else states
        state = states[tile - base, yy[:, :, None] % 512, xx[:, None, :] % 512].masked_fill_(outside, 0)
        return raw, state

    def fetch(self, entries, offsets):
        return self.crops(self.entry_row[entries], self.entry_yx[entries] - 112 + offsets, 224)

    def validation_batch(self, start, count=16):
        """Holdout windows centered where the original run's 128 px windows were: CT, original and thinned labels."""
        coords = self.coords[self.validation_index][start:start + count] + (128 - WINDOW) // 2
        index = np.full(len(coords), self.validation_index)
        raw, state = self.crops(index, coords, WINDOW)
        _, thin = self.crops(index, coords, WINDOW, self.validation_thin, self.validation_start)
        return raw, state, thin

    def validation_coords(self):
        return self.coords[self.validation_index]
