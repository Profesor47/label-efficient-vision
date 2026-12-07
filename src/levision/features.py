"""Extract frozen DINOv2 ViT-S/14 features for CIFAR-10.

    python -m levision.features --out features --img-size 168

The CLS-token embedding (384-d) of every train and test image is stored as
float16 ``.npy`` files. The backbone is never updated.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_cifar10

MODEL_NAME = "vit_small_patch14_dinov2.lvd142m"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def build_backbone(img_size: int = 224) -> torch.nn.Module:
    import timm
    model = timm.create_model(MODEL_NAME, pretrained=True, num_classes=0, img_size=img_size)
    return model.eval()


@torch.inference_mode()
def embed(model: torch.nn.Module, images: np.ndarray, img_size: int, batch_size: int = 128,
          log_every: int = 20) -> np.ndarray:
    feats = []
    t0 = time.time()
    n_batches = (len(images) + batch_size - 1) // batch_size
    for b in range(n_batches):
        x = torch.from_numpy(images[b * batch_size:(b + 1) * batch_size]).permute(0, 3, 1, 2).float() / 255.0
        x = F.interpolate(x, size=(img_size, img_size), mode="bicubic", align_corners=False).clamp_(0, 1)
        x = (x - MEAN) / STD
        feats.append(model(x).numpy().astype(np.float16))
        if (b + 1) % log_every == 0 or b + 1 == n_batches:
            done = min((b + 1) * batch_size, len(images))
            rate = done / (time.time() - t0)
            print(f"  {done:>6}/{len(images)}  {rate:6.1f} img/s  eta {(len(images) - done) / rate / 60:5.1f} min", flush=True)
    return np.concatenate(feats)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="features")
    p.add_argument("--img-size", type=int, default=168)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--threads", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="only embed the first N images (smoke test)")
    a = p.parse_args()

    torch.set_num_threads(a.threads)
    (xtr, ytr), (xte, yte) = load_cifar10()
    if a.limit:
        xtr, ytr, xte, yte = xtr[:a.limit], ytr[:a.limit], xte[:a.limit], yte[:a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model = build_backbone(a.img_size)
    print(f"{MODEL_NAME} at {a.img_size}px, {sum(p.numel() for p in model.parameters())/1e6:.1f} M params")
    for split, x, y in (("test", xte, yte), ("train", xtr, ytr)):
        print(f"embedding {split} ({len(x)} images)")
        f = embed(model, x, a.img_size, a.batch_size)
        np.save(out / f"dinov2_{split}.npy", f)
        np.save(out / f"labels_{split}.npy", y)
    print("done")


if __name__ == "__main__":
    main()
