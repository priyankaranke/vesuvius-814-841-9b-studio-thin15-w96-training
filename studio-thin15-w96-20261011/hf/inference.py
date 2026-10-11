"""Offline tiled inference on a uint8 [16,H,W] array in verified model depth order (96 px model windows).

The model was trained on 96x96 windows with the loss on the central 64x64. Each window contributes its central 64 px,
weighted by a 2D Hann window, and overlapping contributions are averaged. The default stride 32 (half the core) blends
every pixel from 2 x 2 windows, which removes the per-window seams these sparse-label models show under plain tiling;
--stride 64 --blend none reproduces plain non-overlapping central-core tiling (4x fewer windows).
"""
import argparse
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from model import DeepResidualUNet

WINDOW, CORE = 96, 64
BORDER = (WINDOW - CORE) // 2


def crop(array, y, x):
    h, w = array.shape[-2:]
    tile = np.asarray(array[:, max(0, y):min(h, y + WINDOW), max(0, x):min(w, x + WINDOW)])
    padding = ((0, 0), (max(0, -y), max(0, y + WINDOW - h)), (max(0, -x), max(0, x + WINDOW - w)))
    return np.pad(tile, padding, mode="reflect") if any(a or b for a, b in padding) else tile


def load_model(checkpoint, device):
    model = DeepResidualUNet(deeper=False)
    model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
    return model.eval().to(device)


@torch.inference_mode()
def predict(model, volume, output, device="cuda", batch_size=16, amp="bf16", stride=32, blend="hann"):
    if volume.ndim != 3 or volume.shape[0] != 16 or volume.dtype != np.uint8:
        raise ValueError("Expected uint8 [16,H,W], in the verified model depth order")
    if not 1 <= stride <= CORE:
        raise ValueError(f"stride must be in [1, {CORE}] so that every pixel is covered")
    h, w = volume.shape[-2:]
    weight = np.outer(*[np.hanning(CORE + 2)[1:-1]] * 2).astype(np.float32) if blend == "hann" else np.ones((CORE, CORE), np.float32)
    total = np.zeros((h, w), np.float32); norm = np.zeros((h, w), np.float32)
    coords = ((y, x) for y in range(0, h, stride) for x in range(0, w, stride))
    context = torch.autocast("cuda", dtype=torch.bfloat16) if str(device).startswith("cuda") and amp == "bf16" else nullcontext()
    while batch := list(islice(coords, batch_size)):
        raw = np.stack([crop(volume, y - BORDER, x - BORDER) for y, x in batch])
        x = torch.from_numpy(raw[:, None]).to(device=device, dtype=torch.float32).clamp_(0, 200).div_(255)
        with context:
            logits = model(x)
        probability = logits[:, 0, BORDER:BORDER + CORE, BORDER:BORDER + CORE].float().sigmoid().cpu().numpy()
        for (y, x), p in zip(batch, probability):
            hh, ww = min(CORE, h - y), min(CORE, w - x)
            total[y:y + hh, x:x + ww] += (p * weight)[:hh, :ww]; norm[y:y + hh, x:x + ww] += weight[:hh, :ww]
    result = total / norm
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Local .npy uint8 [16,H,W]")
    parser.add_argument("--output", required=True, help="Output .npy float32 [H,W] probabilities")
    parser.add_argument("--checkpoint", help="Local model.safetensors; otherwise download from --repo")
    parser.add_argument("--repo", default="paranke/vesuvius-814-841-9b-resunet-studio-thin15-w96-20261011")
    parser.add_argument("--revision", default="main", help="HF commit or revision; pin for reproducibility")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--amp", default="bf16", choices=["bf16", "fp32"])
    parser.add_argument("--stride", type=int, default=32, help="Tile stride in pixels (1-64); 32 is recommended")
    parser.add_argument("--blend", default="hann", choices=["hann", "none"])
    args = parser.parse_args()
    if Path(args.input).resolve() == Path(args.output).resolve():
        parser.error("Input and output must be different files")
    if Path(args.output).exists():
        parser.error("Output already exists; choose a new filename")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; select --device cpu or install compatible PyTorch")
    if args.device == "cuda" and args.amp == "bf16" and not torch.cuda.is_bf16_supported():
        parser.error("GPU does not support BF16; use --amp fp32")
    checkpoint = args.checkpoint
    if not checkpoint:
        from huggingface_hub import hf_hub_download
        checkpoint = hf_hub_download(args.repo, "model.safetensors", revision=args.revision)
    volume = np.load(args.input, mmap_mode="r", allow_pickle=False)
    model = load_model(checkpoint, args.device)
    predict(model, volume, args.output, args.device, args.batch_size, args.amp, args.stride, args.blend)


if __name__ == "__main__":
    main()
