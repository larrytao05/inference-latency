"""Convert the pinned Qwen2.5-1.5B weights inside the pinned serving image."""

import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
import yaml
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(src: Path, dst: Path, revision: str) -> None:
    cfg = json.loads((src / "config.json").read_text())
    if cfg["model_type"] != "qwen2" or not cfg["tie_word_embeddings"]:
        raise ValueError("Expected Qwen2 with tied embeddings")
    weights = {}
    errors = []
    dtype = torch.float8_e4m3fn
    limit = torch.finfo(dtype).max
    with safe_open(src / "model.safetensors", framework="pt", device="cpu") as f:
        for name in f.keys():
            w = f.get_tensor(name)
            if not name.endswith("_proj.weight"):
                weights[name] = w
                continue
            x = w.float()
            rows, cols = x.shape
            x = x.view(rows // 128, 128, cols // 128, 128)
            scale = x.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-8) / limit
            q = (x / scale).clamp(-limit, limit).to(dtype)
            restored = q.float() * scale
            error = ((restored - x).norm() / x.norm()).item()
            if not 0 <= error < 0.05:
                raise ValueError(f"Unexpected relative error for {name}: {error}")
            errors.append(error)
            weights[name] = q.reshape(rows, cols)
            weights[name + "_scale_inv"] = scale.reshape(rows // 128, cols // 128)
    if len(errors) != 7 * cfg["num_hidden_layers"]:
        raise ValueError("Expected seven projection matrices per layer")
    target = dst / "model.safetensors"
    save_file(weights, target, metadata={"format": "pt"})
    with safe_open(target, framework="pt", device="cpu") as check:
        if set(check.keys()) != set(weights):
            raise ValueError("Checkpoint tensor names changed")
        for key, value in weights.items():
            loaded = check.get_tensor(key)
            if loaded.dtype != value.dtype or not torch.equal(loaded.view(torch.uint8), value.view(torch.uint8)):
                raise ValueError(f"Checkpoint tensor mismatch for {key}")
    for name in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "vocab.json", "merges.txt"):
        shutil.copyfile(src / name, dst / name)
    cfg["quantization_config"] = {
        "quant_method": "fp8", "activation_scheme": "dynamic", "ignored_layers": ["lm_head"],
        "weight_block_size": [128, 128],
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    manifest = {
        "revision": revision, "format": "FP8 E4M3FN 128x128 blocks, dynamic activation",
        "source_sha256": digest(src / "model.safetensors"), "fp8_sha256": digest(target),
        "projections": len(errors), "max_relative_l2_error": max(errors), "bytes": target.stat().st_size,
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


def main() -> None:
    torch.set_num_threads(4)
    config = yaml.safe_load(Path("/config.yaml").read_text())
    if config["model"] != "Qwen/Qwen2.5-1.5B-Instruct":
        raise ValueError("This converter targets Qwen2.5-1.5B-Instruct")
    rev = config["revision"]
    src = Path("/cache/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots") / rev
    out = Path("/output") / rev
    if out.exists():
        meta = json.loads((out / "manifest.json").read_text())
        if digest(out / "model.safetensors") != meta["fp8_sha256"]:
            raise ValueError("Existing FP8 checkpoint failed verification")
        print(json.dumps(meta))
        return
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        convert(src, Path(tmp), rev)
        Path(tmp).rename(out)


if __name__ == "__main__":
    main()
