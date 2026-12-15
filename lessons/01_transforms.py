"""Lesson 01: transforms — PIL <-> tensor, normalize, resize/crop (deterministic with seed).

Concept: transforms are the data pipeline contract between datasets and models.
Use case: every CV training loop (train aug vs eval-clean transforms).
Run: PYTHONPATH=. python -m lessons.01_transforms
"""
import torch
from torchvision import transforms

from lessons.data import canvas_image


def train_transform():
    return transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def eval_transform():
    return transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def main():
    torch.manual_seed(0)
    img = canvas_image("circle")
    out = train_transform()(img)
    print(f"train out {tuple(out.shape)} range=({out.min():.2f},{out.max():.2f})")
    print(f"eval  out {tuple(eval_transform()(img).shape)}")


if __name__ == "__main__":
    main()
