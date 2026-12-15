"""Lesson 04: object detection — Faster R-CNN (MobileNetV3 FPN) forward contract.

Concept: detectors return per-image dicts of boxes/scores/labels (not a single logit vector).
Use case: counting/localising objects; two-stage vs one-stage trade-offs.
Run: PYTHONPATH=. python -m lessons.04_detection
"""
import torch
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn


def build_detector():
    return fasterrcnn_mobilenet_v3_large_320_fpn(weights=None, weights_backbone=None).eval()  # no download: random-init contract demo


def main():
    model = build_detector()
    images = [torch.rand(3, 320, 320)]
    with torch.no_grad():
        out = model(images)[0]
    print(f"boxes {tuple(out['boxes'].shape)} scores[:3]={[round(float(s), 3) for s in out['scores'][:3]]} labels[:3]={out['labels'][:3].tolist()}")


if __name__ == "__main__":
    main()
