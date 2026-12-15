"""Lesson 02: datasets & DataLoader — FakeData, custom Dataset, batching/shuffling.

Concept: Dataset yields (sample, label); DataLoader batches/collates/shuffles.
Use case: wiring any image folder / synthetic set into a training loop.
Run: PYTHONPATH=. python -m lessons.02_datasets
"""
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FakeData

from lessons.data import ShapesDataset


def main():
    torch.manual_seed(0)
    tf = transforms.Compose([transforms.ToTensor()])
    fake = FakeData(size=8, image_size=(3, 16, 16), num_classes=4, transform=tf)
    batch, labels = next(iter(DataLoader(fake, batch_size=4, shuffle=True)))
    print(f"FakeData batch {tuple(batch.shape)} labels={labels.tolist()}")
    shapes = ShapesDataset(10, transform=tf)
    batch2, labels2 = next(iter(DataLoader(shapes, batch_size=4)))
    print(f"ShapesDataset batch {tuple(batch2.shape)} labels={labels2.tolist()}")


if __name__ == "__main__":
    main()
