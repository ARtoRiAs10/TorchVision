"""Lesson 03: torchvision models — resnet18 / mobilenet module shapes (weights=None).

Concept: model_zoo factories build architectures; forward maps (N,3,H,W)->logits.
Use case: picking a backbone (accuracy vs latency trade-off), transfer learning base.
Run: PYTHONPATH=. python -m lessons.03_models
"""
import torch
from torchvision import models


def build(name: str):
    name = name.lower()
    if name == "resnet18":
        return models.resnet18(weights=None)
    if name == "mobilenet":
        return models.mobilenet_v3_small(weights=None)
    raise ValueError(f"unknown model {name!r} (try resnet18|mobilenet)")


def param_count(model):
    return sum(p.numel() for p in model.parameters())


def main():
    x = torch.randn(2, 3, 224, 224)
    for name in ("resnet18", "mobilenet"):
        m = build(name).eval()
        with torch.no_grad():
            out = m(x)
        print(f"{name}: params={param_count(m)/1e6:.2f}M out={tuple(out.shape)}")


if __name__ == "__main__":
    main()
