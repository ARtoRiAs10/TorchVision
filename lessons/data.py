"""Synthetic vision data helpers (no downloads): shapes dataset + PIL canvases."""
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset


def canvas_image(kind: str, size=64, seed=0):
    """Render a filled circle (label 0) or square (label 1) on black, jittered by seed."""
    g = torch.Generator().manual_seed(seed)
    img = Image.new("RGB", (size, size), (0, 0, 0))
    d = ImageDraw.Draw(img)
    r = 10 + int(torch.randint(0, 8, (1,), generator=g).item())
    cx = size // 2 + int(torch.randint(-6, 7, (1,), generator=g).item())
    cy = size // 2 + int(torch.randint(-6, 7, (1,), generator=g).item())
    if kind == "circle":
        d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(230, 80, 60))
    else:
        d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=(60, 120, 230))
    return img


class ShapesDataset(Dataset):
    """Deterministic synthetic classification set (circles vs squares)."""

    def __init__(self, n_per_class=40, transform=None, seed=42):
        self.items = []
        for i in range(n_per_class):
            self.items.append((canvas_image("circle", seed=seed * 1000 + i), 0))
            self.items.append((canvas_image("square", seed=seed * 1000 + 500 + i), 1))
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        img, label = self.items[idx]
        if self.transform:
            img = self.transform(img)
        return img, label
