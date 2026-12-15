# Contributing

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt onnx
ruff check lessons tests benchmarks
PYTHONPATH=. python -m pytest tests -q
PYTHONPATH=. python -m lessons.03_models
```

Rules: lessons stay synthetic + `weights=None` (no downloads in tests); upstream notebooks keep attribution. GPL-3.0-or-later (own code).
