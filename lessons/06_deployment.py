"""Lesson 06: deployment formats — TorchScript scripting + ONNX export of a tiny model.

Concept: export once (script/ONNX), serve anywhere (C++/mobile/onnxruntime) without Python training code.
Use case: shipping models to edge/mobile, decoupling training from serving.
Run: PYTHONPATH=. python -m lessons.06_deployment
"""
import tempfile
from pathlib import Path

import torch
from torch import nn


class TinyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(3 * 32 * 32, 16), nn.ReLU(), nn.Linear(16, 2))

    def forward(self, x):
        return self.fc(x)


def main():
    model = TinyNet().eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)
    with tempfile.TemporaryDirectory() as tmp:
        scripted = torch.jit.script(model)
        loaded = torch.jit.load(torch.jit.save(scripted, f"{tmp}/tiny.pt") or f"{tmp}/tiny.pt")
        with torch.no_grad():
            got = loaded(x)
        print(f"torchscript allclose={torch.allclose(expected, got, atol=1e-6)}")
        onnx_path = f"{tmp}/tiny.onnx"
        torch.onnx.export(model, x, onnx_path, input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}}, dynamo=False)
        print(f"onnx bytes={Path(onnx_path).stat().st_size}")


if __name__ == "__main__":
    main()
