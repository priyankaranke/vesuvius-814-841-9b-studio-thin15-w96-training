"""Locally proportional thinning of the Studio sparse labels (0 unknown, 1 background, 2 ink).

The width rule, protected skeleton and topology checks are the Thin25 experiment's `shrink_component`
(paranke/vesuvius-expanded9-resunet-thin25, training/thin_labels.py), unchanged; only the fraction differs. Each ink
component keeps approximately (1 - fraction) of its local stroke width, fraction/2 from each side. Removed ink pixels
become background (1): the annotated edge of a stroke is supervised as "not core ink". Unknown and background pixels
are unchanged. Whole components are processed on the full canvas, so tiles cannot create seams.

  python thin_labels.py                    # every dataset with samples: prepared/<id>/labels-thin15.npy + thin15.json
  python thin_labels.py --ids A B --force  # selected datasets, overwriting existing outputs
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import euler_number
from skimage.morphology import skeletonize

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / 'donor-studio-resunet-scratch-20260926'
sys.path.insert(0, str(BASE))
from studio_env import localize  # noqa: E402

FRACTION = 0.15
NAME = 'labels-thin15.npy'
CONNECTIVITY = np.ones((3, 3), dtype=bool)


def shrink_component(mask, fraction):
    """Thin25's rule. db approximates distance to the pixel edge, ds to the centerline. Along a straight stroke
    db+ds is its half-width, so db >= f*(db+ds) removes f/2 of the width from each side. A protected skeleton
    retains narrow connections; a changed component or hole count falls back to the original component."""
    skeleton = skeletonize(mask, method='zhang')
    db = np.maximum(ndi.distance_transform_edt(mask) - 0.5, 0.0)
    ds = ndi.distance_transform_edt(~skeleton)
    candidate = mask & ((db >= fraction * (db + ds)) | skeleton)
    result = ndi.binary_propagation(skeleton, structure=CONNECTIVITY, mask=candidate)
    fallback = (ndi.label(result, structure=CONNECTIVITY)[1] != 1 or
                euler_number(result, connectivity=2) != euler_number(mask, connectivity=2))
    if fallback:
        result = mask.copy()
    return result, fallback


def thin_state(state, fraction=FRACTION):
    if state.ndim != 2 or state.dtype != np.uint8 or not set(np.unique(state).tolist()) <= {0, 1, 2}:
        raise ValueError('Expected a 2D uint8 categorical label (0 unknown, 1 background, 2 ink)')
    ink = state == 2
    components, count = ndi.label(ink, structure=CONNECTIVITY)
    output = state.copy(); fallbacks = 0
    for ident, slices in enumerate(ndi.find_objects(components), 1):
        if slices is None:
            continue
        mask = np.pad(components[slices] == ident, 1)
        core, fallback = shrink_component(mask, fraction)
        removed = mask[1:-1, 1:-1] & ~core[1:-1, 1:-1]
        output[slices][removed] = 1
        fallbacks += int(fallback)
    before, after = int(ink.sum()), int((output == 2).sum())
    return output, dict(fraction=fraction, ink_components=int(count), topology_fallback_components=fallbacks,
                        ink_before=before, ink_after=after, removed_ink_fraction=1 - after / before if before else 0.,
                        background_before=int((state == 1).sum()), background_after=int((output == 1).sum()))


def one(folder, force=False):
    folder = Path(folder); out = folder / NAME
    if out.exists() and (folder / 'thin15.json').exists() and not force:
        return json.loads((folder / 'thin15.json').read_text())
    start = time.monotonic(); state = np.load(folder / 'labels.npy')
    thinned, stats = thin_state(state)
    tmp = folder / (NAME + '.tmp'); np.save(tmp.open('wb'), thinned); tmp.replace(out)
    stats.update(id=folder.name, sha256=hashlib.sha256(out.read_bytes()).hexdigest(), seconds=round(time.monotonic() - start, 1))
    (folder / 'thin15.json').write_text(json.dumps(stats, indent=1) + '\n')
    return stats


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--ids', nargs='*'); ap.add_argument('--force', action='store_true')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2)); a = ap.parse_args()
    doc = json.loads((BASE / 'data.json').read_text())
    rows = [r for r in doc['segments'] if r['samples'] and (not a.ids or r['id'] in a.ids)]
    folders = sorted((localize(r['folder']) for r in rows), key=lambda f: -(f / 'labels.npy').stat().st_size)
    results = []
    with ProcessPoolExecutor(a.workers) as pool:
        for s in pool.map(one, folders, [a.force] * len(folders)):
            results.append(s); print('THIN', s['id'], f"removed {s['removed_ink_fraction']:.4f}", 'fallbacks', s['topology_fallback_components'], flush=True)
    before = sum(s['ink_before'] for s in results); after = sum(s['ink_after'] for s in results)
    summary = dict(fraction=FRACTION, datasets=len(results), ink_before=before, ink_after=after,
                   removed_ink_fraction=1 - after / before, topology_fallback_components=sum(s['topology_fallback_components'] for s in results),
                   ink_components=sum(s['ink_components'] for s in results),
                   sha256={s['id']: s['sha256'] for s in sorted(results, key=lambda s: s['id'])})
    if not a.ids:
        (HERE / 'thin15-labels.json').write_text(json.dumps(summary, indent=1) + '\n')
    print('THIN_SUMMARY', json.dumps({k: v for k, v in summary.items() if k != 'sha256'}), flush=True)


if __name__ == '__main__':
    main()
