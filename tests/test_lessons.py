import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


def load(lesson, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / lesson)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def test_01_transform_shapes_and_range():
    m = load("01_transforms.py", "v01")
    from lessons.data import canvas_image

    out = m.eval_transform()(canvas_image("square"))
    assert tuple(out.shape) == (3, 32, 32)
    assert out.min() >= -1.0 and out.max() <= 1.0


def test_02_shapes_dataset_labels():
    from torch.utils.data import DataLoader
    from torchvision import transforms

    from lessons.data import ShapesDataset

    ds = ShapesDataset(5, transform=transforms.ToTensor())
    x, y = next(iter(DataLoader(ds, batch_size=4)))
    assert tuple(x.shape) == (4, 3, 64, 64) and set(y.tolist()) <= {0, 1}


def test_03_model_shapes_and_params():
    m = load("03_models.py", "v03")
    x = torch.randn(1, 3, 64, 64)
    for name in ("resnet18", "mobilenet"):
        model = m.build(name).eval()
        with torch.no_grad():
            assert tuple(model(x).shape) == (1, 1000)
    assert m.param_count(m.build("resnet18")) > m.param_count(m.build("mobilenet"))


def test_04_detection_contract():
    m = load("04_detection.py", "v04")
    model = m.build_detector()
    with torch.no_grad():
        out = model([torch.rand(3, 320, 320)])[0]
    assert out["boxes"].dim() == 2 and out["boxes"].shape[1] == 4
    assert len(out["scores"]) == len(out["labels"]) == len(out["boxes"])


def test_05_transfer_learning_head_learns():
    m = load("05_transfer_learning.py", "v05")
    r = m.train_head(epochs=12)
    assert r["test_accuracy"] > 0.8, r
    assert r["trainable_params"] == 1026  # only the 512->2 head trains


def test_06_torchscript_equivalence(tmp_path):
    m = load("06_deployment.py", "v06")
    model = m.TinyNet().eval()
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        expected = model(x)
        scripted = torch.jit.script(model)
        path = str(tmp_path / "tiny.pt")
        torch.jit.save(scripted, path)
        got = torch.jit.load(path)(x)
    assert torch.allclose(expected, got, atol=1e-6)
