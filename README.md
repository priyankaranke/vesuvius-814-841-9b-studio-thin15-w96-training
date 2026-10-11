# Studio ink model, thin15-w96 (PHerc0814 / PHerc0841 / PHerc0009B) — training stack

Everything needed to train the **Studio thin15-w96** ink model from random initialization, continue its training, or run
inference. This is the [Studio model](https://huggingface.co/paranke/vesuvius-814-841-9b-resunet-studio-20260926)'s
recipe with three changes, aimed at thinner, better separated strokes in the ink predictions:

| | Studio (2026-09-26) | **thin15-w96 (2026-10-11)** |
| --- | --- | --- |
| Training labels | Donor Studio sparse ink / background labels | the same labels with ink strokes **15% thinner** (local stroke width; the removed edges become background) |
| Model input window | 128 × 128 px (16 planes) | **96 × 96 px** (16 planes) |
| Loss region | central 96 × 96 px | central **64 × 64 px** (the same 16 px edge margin) |
| Length | 10 epochs planned, paused after 9 (74,250 updates) | **5 epochs** (41,250 updates); the learning-rate schedule spans the 5 epochs |
| Training GPU | NVIDIA GH200 | NVIDIA H100 PCIe 80 GB |

Everything else is unchanged: the `DeepResidualUNet(deeper=False)` architecture (223,355,921 parameters), the data plan
(`data.json`: the same 424,425 training entries, holdout and exclusions), the native CT tiles, the sampler and all seeds
(the 5 epochs see exactly the original run's first 5 epochs of data order), the augmentation, effective batch 64 (4 × 16),
BF16 + `torch.compile`, fused AdamW, peak learning rate 2e-4 with 3% warm-up and cosine decay to 0.1×, weight decay 0.01,
gradient clipping 1.0, and the masked 0.5 BCE + 0.5 Dice loss with contributing-example accumulation. No PHerc0211,
Scroll 1 or pretrained data is used.

## Where everything lives

| Location | Contents |
| --- | --- |
| [HF model `paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011`](https://huggingface.co/paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011) | Final (epoch-5) `model.safetensors`, model card, `inference.py`, `model.py`, training records |
| [HF dataset `paranke/vesuvius-814-841-9b-studio-thin15-w96-training-data`](https://huggingface.co/datasets/paranke/vesuvius-814-841-9b-studio-thin15-w96-training-data) | Training data (per-dataset plans, original and thinned labels, native CT tiles), run records, the resumable end-of-run checkpoint, per-epoch weights; the geometry backup, renderer and label snapshot needed only to re-render the CT |
| This repository | Label thinning, training, inference and verification code; the parent Studio stack (data preparation, CT rendering) unchanged; pinned environment; this run's per-update log (`studio-thin15-w96-20261011/reference/`) |

The Hugging Face repositories are private for now: downloading needs a Hugging Face read token with access to them (put
it in `.env` as `HF_TOKEN`, or run `hf auth login`). Once they are public, no token is needed. Weights & Biases logging
is optional and off by default.

## Layout

- `studio-thin15-w96-20261011/` — **this run**: `thin_labels.py` (label thinning), `thin_examples.py` (review sheets),
  `sparse_data.py` (96 px window, thinned labels), `train.py`, `hf/` (inference package), `thin15-labels.json`
  (per-dataset statistics and SHA-256 of every thinned label file), run records after training.
- `donor-studio-resunet-scratch-20260926/` — the parent Studio run, unchanged: its frozen data plan (`data.json`, used as
  is), data preparation and CT rendering code, and its own training code and records.
- `pherc1447-architecture-study-20260906/` — the model (`small_unets.py`) and augmentation (`scroll_augment.py`), unchanged.
- The remaining folders hold code the parent run's preparation imports.

## Requirements

- One NVIDIA GPU with at least 80 GB of memory: all 8,340 CT tiles and their labels are kept on the GPU (34.6 GiB, plus
  a 36 GiB working margin the loader checks). The run used an NVIDIA H100 PCIe 80 GB: 52.8 GB peak, 0.91–1.03 s per update
  (the GPU ran at its thermal limit), 11.6 h for the 41,250 updates.
- Python 3.11 and the exact packages in `requirements-training.txt` (PyTorch 2.13.0 + CUDA 13.0, cuDNN 9.20).
- About 90 GB of disk for the training data (+2.7 GB for the resumable checkpoint).

## Reproduce the run

```bash
git clone https://github.com/priyankaranke/vesuvius-814-841-9b-studio-thin15-w96-training.git studio && cd studio
uv venv --python 3.11.16 .venv
uv pip install --python .venv --index-strategy unsafe-best-match -r requirements-training.txt
#   (or: python3.11 -m venv .venv && .venv/bin/pip install -r requirements-training.txt)
cp .env.example .env               # optional settings; HF_TOKEN only while the data is private
.venv/bin/python download_data.py  # ~89 GB, every file checked against the Hub record of the pinned revision
cd studio-thin15-w96-20261011
../.venv/bin/python train.py       # 5 epochs from scratch; writes training.jsonl, checkpoints/, progress.json
```

- The thinned labels (`prepared/<id>/labels-thin15.npy`) are part of the download. To regenerate them from the original
  labels: `../.venv/bin/python thin_labels.py --force`; the result is deterministic, and each file's SHA-256 must equal the
  one in `thin15-labels.json` (`train.py` hashes that file into the run configuration).
- **Check that it is the same run:** `../.venv/bin/python ../compare_runs.py training.jsonl` compares with this run's log
  (`reference/training-20261011.jsonl`): learning rate, contributing / empty example counts, offset and epoch must match
  exactly on every update; losses closely (BF16 arithmetic and `torch.compile` are not bit-for-bit across machines).
- **Short check:** `STUDIO_MAX_UPDATES=300 ../.venv/bin/python train.py`, then `compare_runs.py`.
- **Continue training:** `download_data.py --resume-checkpoint` places `checkpoints/resume.pt` (model, optimizer and RNG
  states after the last update). `train.py` resumes from it and refuses a different configuration. The run is complete
  after 5 epochs with the learning rate decayed to 0.1× peak; more epochs need a new learning-rate plan (for example a
  new `STUDIO_EPOCHS`, which is a different run configuration, starting from these weights and optimizer state).
- **Weights & Biases:** set `STUDIO_WANDB=1` (and `WANDB_ENTITY` / `WANDB_PROJECT`) in `.env`; credentials come from
  `wandb login`.

## Label thinning

`thin_labels.py` reuses the width rule of the earlier Thin25 experiment
([`paranke/vesuvius-expanded9-resunet-thin25`](https://huggingface.co/paranke/vesuvius-expanded9-resunet-thin25),
`training/thin_labels.py`) with fraction 0.15. For every connected ink component, on the full label canvas: a pixel at
distance `db` from the stroke edge and `ds` from the stroke's centerline (Zhang skeleton) stays ink when
`db >= 0.15 · (db + ds)`, which removes 7.5% of the local stroke width from each side; the skeleton is always kept, and a
component whose connectivity or hole count would change keeps its original shape. Removed ink pixels become background
(1); unknown (0) and background pixels are unchanged.

Over the 199 datasets with samples: 98,468,316 → 82,349,244 ink pixels (16.4% removed; 14.8%–18.6% per dataset),
2,032 ink components, no topology fallbacks. Strokes in these labels are typically 30–40 px wide, so about 2–3 px come
off each edge. Review sheets on real training tiles: `thin15-examples-wide.png` (whole letters) and `thin15-examples.png`
(close-ups); red = kept ink, yellow = removed edge, blue = background.

The holdout (`841-expanded-layer-03-approved-r000001`) is scored on its **original** labels (the primary metrics,
comparable with the Studio run) and, as `validation_thin`, on its thinned labels.

## Inference

`studio-thin15-w96-20261011/hf/` is the published inference package (`inference.py`, `model.py`): `[16, H, W]` uint8
surface planes in model depth order, `clip(raw, 0, 200) / 255`, **96 px windows**, central 64 px output, Hann-weighted
blending at stride 32 by default, so every pixel is blended from 2 × 2 windows (`--stride 64 --blend none` gives plain
non-overlapping tiling). Like the Studio model, these sparse-label models show visible per-window seams under plain tiling;
in a check on a holdout tile, stride 48 still left seams and stride 32 removed them. The network is fully
convolutional, but it was trained on 96 px windows only; use 96 px windows and the same depth order and preprocessing as
the Studio model.

## Re-render the training data from the public scans (optional)

The dataset already holds the rendered CT. To regenerate it, follow the parent stack in
`donor-studio-resunet-scratch-20260926/` (`rebuild_select.py`, `render_rebuild.py`), with `download_data.py --all` for the
geometry backup, renderer build and label snapshot. Its 2026-10-10 rebuild was checked against the Studio run's logged
holdout scores (see the [Studio training repository](https://github.com/priyankaranke/vesuvius-814-841-9b-studio-training)).

## Results (2026-10-11)

The run completed all 5 epochs (41,250 updates, one launch, no restarts or non-finite losses) on one H100 PCIe in 11.6 h.
`studio-thin15-w96-20261011/`: `config.json`, `training-result.json`, `weights.json` (SHA-256 of every exported
weight file; each tensor checked for exact equality with its checkpoint), `reference/training-20261011.jsonl`
(per-update log), `loss-curves.png`, `holdout-epoch-5.png`.

| Epoch | Holdout AP | Holdout ROC-AUC | Holdout loss (central 64 px) | AP on thinned holdout labels |
|---|---:|---:|---:|---:|
| 1 | 0.704 | 0.827 | 0.567 | 0.635 |
| 2 | 0.731 | 0.815 | 0.720 | 0.678 |
| 3 | 0.732 | 0.820 | 0.548 | 0.676 |
| 4 | 0.757 | 0.823 | 0.630 | 0.708 |
| **5** | **0.768** | **0.833** | 0.649 | 0.718 |

AP / ROC-AUC use the same central 32 px holdout pixels as the Studio run (15,791 ink / 29,558 background), which
scored AP 0.766 / ROC-AUC 0.830 at its epoch 9; the holdout losses are not comparable (64 px vs 96 px region). Mean
training loss per epoch: 0.608, 0.554, 0.519, 0.494, 0.478. Gradient norms ran higher than in the Studio run (epoch-5
median 1.27 against 0.55–0.88; 63% of epoch-5 updates clipped at 1.0, against 5–44%), consistent with fewer
supervised pixels per example in the smaller loss region and the thinned edges.

Over the whole holdout region with Hann-blended tiling (`holdout-epoch-5.png`), the final model scores AP 0.775
against Studio epoch 9's 0.794, with mean probability 0.140 on background (Studio 0.137) and 0.414 on the
thinned-away stroke edges (Studio 0.444). These sparse metrics cover one held-out region; they do not establish
generalization to other scrolls, thinner strokes on other scrolls, or calibrated probabilities.

![Training and validation](studio-thin15-w96-20261011/loss-curves.png)
