"""Benchmarks — model forward latency on CPU (synthetic inputs, weights=None).
Run: PYTHONPATH=. python benchmarks/bench.py"""
import sys
import timeit
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import importlib.util

import torch

_spec = importlib.util.spec_from_file_location("v03bench", Path(__file__).resolve().parents[1] / "lessons" / "03_models.py")
_mod = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_mod)
build = _mod.build

x = torch.randn(1, 3, 224, 224)
for name in ("resnet18", "mobilenet"):
    model = build(name).eval()
    with torch.no_grad():
        n = 20
        dt = timeit.timeit(lambda m=model: m(x), number=n)
    print(f"{name} forward 224x224: {dt/n*1000:.1f} ms/image")
