"""Export the run's weights to safetensors and check every tensor for exact equality with its checkpoint.

  python export_weights.py   # checkpoints/last.pt -> hf/model.safetensors; checkpoints/epoch-N.pt -> weights/epoch-N.safetensors
"""
import hashlib, json
from pathlib import Path
import torch
from safetensors.torch import load_file, save_file

HERE = Path(__file__).resolve().parent


def export(source, dest):
    state = torch.load(source, map_location='cpu', weights_only=False, mmap=True)['state_dict']
    tensors = {k: v.contiguous() for k, v in state.items()}
    dest.parent.mkdir(parents=True, exist_ok=True); save_file(tensors, str(dest))
    back = load_file(str(dest))
    assert back.keys() == tensors.keys() and all(torch.equal(back[k], tensors[k]) and back[k].dtype == tensors[k].dtype for k in tensors)
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    return dict(source=source.name, source_sha256=digest(source), safetensors=str(dest.relative_to(HERE)),
                safetensors_sha256=digest(dest), tensors=len(tensors), exact=True)


def main():
    out = [export(HERE / 'checkpoints/last.pt', HERE / 'hf/model.safetensors')]
    for p in sorted((HERE / 'checkpoints').glob('epoch-*.pt')):
        out.append(export(p, HERE / 'weights' / (p.stem + '.safetensors')))
    (HERE / 'weights.json').write_text(json.dumps(out, indent=1) + '\n'); print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
