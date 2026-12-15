# Changelog

## 1.1.0
- Added `lessons/` 01–06: transforms, datasets/DataLoader, model zoo (resnet18 vs mobilenet: 8.0× latency gap measured), detection output contract (no-download fix via `weights_backbone=None`), transfer learning (frozen backbone, 1,026-param head, held-out 1.000 on synthetic shapes), TorchScript/ONNX export equivalence.
- Index with concepts + use cases in `lessons/README.md`; upstream notebooks retained with attribution (AUDIT.md).
- Tests: 8 (lessons + BDD). CI on CPU torch.

## 1.0.0
- Upstream torchvision tutorial notebooks collection.
