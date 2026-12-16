"""Regression coverage for conservative framework provenance and mode flags."""

import pytest

from astscribe import NotebookAnalyzer, analyze


@pytest.mark.parametrize("source", [
    "from .torch import zeros\nx = zeros(3)",
    "from ..torch import zeros\nx = zeros(3)",
    "import torch\nfrom custom_backend import *\nx = torch.zeros(3)",
    "from torch import zeros as z\nfrom custom_backend import *\nx = z(3)",
])
def test_unverified_import_does_not_imply_pytorch(source: str) -> None:
    assert not any(op.kind == "tensor_creation" for op in analyze(source).operations)


def test_explicit_import_restores_framework_after_wildcard() -> None:
    notebook = NotebookAnalyzer.from_cells([
        "import torch", "from custom_backend import *", "x = torch.zeros(3)",
        "import torch", "x = torch.zeros(3)",
    ])
    assert not any(op.kind == "tensor_creation" for op in notebook.results[2].operations)
    assert any(op.kind == "tensor_creation" for op in notebook.results[4].operations)


@pytest.mark.parametrize("source", [
    "model.train(False)",
    "model.train(mode=False)",
    "flag = False\nmodel.train(flag)",
])
def test_train_false_is_evaluation_mode(source: str) -> None:
    kinds = {op.kind for op in analyze(source).operations}
    assert "evaluation_mode" in kinds
    assert "training_mode" not in kinds


@pytest.mark.parametrize("source, kind", [
    ("model.train(flag)", "training_mode"),
    ("with torch.inference_mode(False):\n    model(x)", "inference_mode"),
    ("with torch.inference_mode(mode=flag):\n    model(x)", "inference_mode"),
    ("with torch.autocast('cpu', enabled=False):\n    model(x)", "automatic_mixed_precision"),
    ("with torch.autocast('cpu', None, False):\n    model(x)", "automatic_mixed_precision"),
    ("with torch.cuda.amp.autocast(False):\n    model(x)", "automatic_mixed_precision"),
    ("with torch.autocast('cpu', enabled=flag):\n    model(x)", "automatic_mixed_precision"),
])
def test_disabled_or_unknown_flag_does_not_claim_activation(source: str, kind: str) -> None:
    assert not any(op.kind == kind for op in analyze(source).operations)


@pytest.mark.parametrize("source", [
    "from sklearn.ensemble import RandomForestClassifier\n"
    "classifier = RandomForestClassifier()\nclassifier.eval()",
    "class Worker: pass\nmodel = Worker()\nmodel.train()",
    "custom.eval()",
    "import numpy as np\nx = np.array([1])\nx.backward()",
])
def test_incompatible_receivers_do_not_imply_torch_operations(source: str) -> None:
    assert not any(op.kind in {"training_mode", "evaluation_mode", "backward_pass"}
                   for op in analyze(source).operations)


def test_known_torch_model_and_enabled_modes_remain_supported() -> None:
    result = analyze(
        "import torch\nnet = torch.nn.Linear(2, 1)\nnet.eval()\n"
        "with torch.inference_mode(True):\n    model(x)\n"
        "with torch.autocast('cpu', enabled=True):\n    model(x)"
    )
    kinds = {op.kind for op in result.operations}
    assert {"evaluation_mode", "inference_mode", "automatic_mixed_precision"} <= kinds
