"""Lesson 05: transfer learning — freeze a ResNet backbone, train only a new head.

Concept: pretrained features + small task head beats training from scratch on small data.
Use case: custom classifiers with little labelled data (here: synthetic shapes, random-init backbone stand-in so it runs offline with weights=None).
Run: PYTHONPATH=. python -m lessons.05_transfer_learning
"""
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet18

from lessons.data import ShapesDataset


def build_frozen_classifier(n_classes=2):
    model = resnet18(weights=None)
    for p in model.parameters():
        p.requires_grad = False  # freeze backbone
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


def train_head(epochs=15, seed=42, n_per_class=40):
    torch.manual_seed(seed)
    tf = transforms.Compose([transforms.Resize((64, 64)), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = ShapesDataset(n_per_class, transform=tf, seed=seed)
    n_train = int(0.8 * len(ds))
    train_dl = DataLoader(ds, batch_size=16, shuffle=True)
    model = build_frozen_classifier()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    loss_fn = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for x, y in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward(); opt.step()
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.eval()
    with torch.no_grad():
        xs, ys = [], []
        for i in range(n_train, len(ds)):
            x, y = ds[i]; xs.append(x); ys.append(y)
        acc = (model(torch.stack(xs)).argmax(-1) == torch.tensor(ys)).float().mean().item()
    return {"test_accuracy": round(float(acc), 4), "trainable_params": trainable}


def main():
    print(train_head())


if __name__ == "__main__":
    main()
