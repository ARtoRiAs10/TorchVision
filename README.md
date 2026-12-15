# TorchVision — practice repo (notebooks + core lessons)

Two layers: **upstream torchvision tutorial notebooks** (`notebook/` — adversarial examples, ViT deployment, spatial transformer networks, detection fine-tuning, transfer learning, whole-slide imaging) and original **core-topic lessons** (`lessons/01–06`) that run offline on synthetic images with no weight downloads.

## Lessons (core topics)
| # | Lesson | Concepts | Use case |
|---|---|---|---|
| 01 | `lessons/01_transforms.py` | PIL/tensor, resize, normalize | data pipelines |
| 02 | `lessons/02_datasets.py` | FakeData, custom Dataset, DataLoader | training loops |
| 03 | `lessons/03_models.py` | resnet18 vs mobilenet shapes/params | backbone selection |
| 04 | `lessons/04_detection.py` | Faster R-CNN output contract | object detection |
| 05 | `lessons/05_transfer_learning.py` | freeze backbone, train head | small-data classifiers |
| 06 | `lessons/06_deployment.py` | TorchScript + ONNX export | edge/mobile serving |

Full index: [`lessons/README.md`](lessons/README.md).

## Quick start
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=. python -m lessons.03_models
PYTHONPATH=. python -m lessons.05_transfer_learning
```

## Tests & benchmarks
```bash
ruff check lessons tests benchmarks
PYTHONPATH=. python -m pytest tests -q     # 8 tests
PYTHONPATH=. python benchmarks/bench.py
```

## Benchmark results (measured — [BENCHMARKS.md](BENCHMARKS.md))
| Model (224×224, CPU) | Params | Latency |
|---|---|---|
| mobilenet_v3_small | 2.54M | **10.5 ms/img** |
| resnet18 | 11.69M | 84.5 ms/img (**8.0× slower**) |

Transfer head (1,026 trainable params, frozen backbone): held-out **1.000** on synthetic shapes.

## What improved — X improved Y by doing Z
| X (before) | Improved Y (after) | By doing Z |
|---|---|---|
| Upstream notebooks only (advanced/heavyweight) | Runnable fundamentals path | Added synthetic lessons 01–06 (transforms→datasets→models→detection→transfer→deployment) |
| Detector builder silently downloads backbone weights | Zero-download lessons | `weights=None` + `weights_backbone=None` (documented in lesson 04) |
| No tests/CI | 8 tests + CPU CI | Contract tests per lesson + BDD transfer/scenario checks |

## Architecture
```mermaid
flowchart LR
  DS["lessons/data.py<br/>synthetic shapes"] --> T["01 transforms"]
  T --> DL["02 datasets/DataLoader"]
  DL --> M["03 models · 04 detection"]
  M --> TL["05 transfer learning<br/>frozen backbone + head"]
  TL --> DEP["06 TorchScript/ONNX"]
```

## Deployment
Learning repo: run lessons locally or in any CPU container. For serving your own trained models, export with lesson 06's TorchScript/ONNX path and serve via onnxruntime/a mobile runtime — keep checkpoints `weights_only`-safe (SECURITY.md).

## Docs & license
[AUDIT.md](AUDIT.md) (upstream attribution) · [BENCHMARKS.md](BENCHMARKS.md) · [SECURITY.md](SECURITY.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) · [lessons/README.md](lessons/README.md)
License: **GPL-3.0-or-later** for this repo's own code (see [LICENSE](LICENSE)); upstream notebooks keep their original terms.
