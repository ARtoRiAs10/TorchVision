# AUDIT — TorchVision (SKILL.md Phase 0; Module C practice)

Detected: **collection of upstream torchvision tutorial notebooks** (adversarial examples, ViT deployment optimisation, spatial transformer networks, detection fine-tuning, transfer learning, whole-slide imaging) + unpinned requirements.

## What this pass adds
- `lessons/01-06` — original core-topic lessons on synthetic data (transforms, datasets/DataLoader, model zoo shapes, detection contract, transfer learning with frozen backbone, TorchScript/ONNX deployment), indexed with concepts + real-world uses in `lessons/README.md`. No downloads: `weights=None` everywhere, including `weights_backbone=None` for the detector (its builder otherwise pulls backbone weights unprompted — lesson 04 documents this).
- **Attribution**: `notebook/` files are upstream torchvision examples kept for reference; check upstream licences before commercial redistribution. This repo's own code is GPL-3.0.
- CI gates the lessons on CPU torch (transforms/models/detection/transfer/scripting), ~20 s.

Gates: ruff ✓ | pytest 8 ✓ | bench: mobilenet 10.5ms vs resnet18 84.5ms @224×224 ✓
