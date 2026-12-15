"""BDD scenarios mirroring tests/bdd/torchvision.feature."""
import importlib.util
from pathlib import Path

import pytest
import torch
from pytest_bdd import given, scenario, then, when

ROOT = Path(__file__).resolve().parents[2]


def load(lesson, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "lessons" / lesson)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def state():
    return {}


@scenario("torchvision.feature", "Transfer-learned head beats chance on synthetic shapes")
def test_transfer(): pass


@scenario("torchvision.feature", "Model output contract")
def test_contract(): pass


@given("circle-vs-square synthetic images")
def given_shapes(state):
    state["ready"] = True


@given("a resnet18 with random initialisation")
def given_resnet(state):
    state["model"] = load("03_models.py", "v03bdd").build("resnet18").eval()


@when("I freeze the backbone and train only the head")
def when_train(state):
    state["result"] = load("05_transfer_learning.py", "v05bdd").train_head(epochs=12)


@when("I run a 64x64 batch through it")
def when_run(state):
    with torch.no_grad():
        state["out"] = state["model"](torch.randn(2, 3, 64, 64))


@then("held-out accuracy exceeds 0.8")
def then_acc(state):
    assert state["result"]["test_accuracy"] > 0.8


@then("I get 1000 logits per image")
def then_logits(state):
    assert tuple(state["out"].shape) == (2, 1000)
