# Torchvision lessons (core topics, runnable offline)

| # | Lesson | Core concepts | Real-world use |
|---|---|---|---|
| 01 | `01_transforms.py` | PIL<->tensor, resize/crop, normalize (train vs eval) | every CV data pipeline |
| 02 | `02_datasets.py` | FakeData, custom Dataset, DataLoader batching | wiring folders into training loops |
| 03 | `03_models.py` | resnet18 vs mobilenet_v3_small shapes/params | backbone selection (accuracy vs latency) |
| 04 | `04_detection.py` | Faster R-CNN output contract (boxes/scores/labels) | object localisation/counting |
| 05 | `05_transfer_learning.py` | freeze backbone, train head only | small-data custom classifiers |
| 06 | `06_deployment.py` | TorchScript + ONNX export equivalence | edge/mobile serving |

Run: `PYTHONPATH=. python -m lessons.03_models` (weights=None everywhere — no downloads).
Upstream tutorial notebooks remain in `../notebook/` (adversarial examples, ViT deployment, STN, detection fine-tuning, transfer learning, whole-slide imaging) — attribution in root AUDIT.md.
