# Benchmarks — TorchVision

Reproduce: `PYTHONPATH=. python benchmarks/bench.py` (CPU, synthetic 224×224, weights=None).

| Model | Params | Forward latency |
|---|---|---|
| resnet18 | 11.69M | 84.5 ms/image |
| mobilenet_v3_small | 2.54M | **10.5 ms/image (8.0× faster)** |

Transfer-learning check (lesson 05): frozen random-init ResNet18 backbone + 1,026-param
head reaches **1.000 held-out accuracy** on synthetic circle-vs-square shapes (chance 0.5).
Tests: **8 passing** (transforms, datasets, model contracts, detection output shape,
transfer head, TorchScript equivalence, BDD). Lessons run with `weights=None` +
`weights_backbone=None` — zero downloads (the detection builder otherwise downloads
backbone weights even when you asked for random init; lesson 04 shows the fix).
