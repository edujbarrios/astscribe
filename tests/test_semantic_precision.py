"""Regression cases for lexical state, path alternatives and procedure correlation."""
from types import SimpleNamespace

import pytest

from astscribe import NotebookAnalyzer, SemanticRegistry, analyze
from astscribe.sir import Operation


@pytest.mark.parametrize("source", [
    "import torch\ndef f(torch):\n    return torch.zeros(3)",
    "import torch as t\ndef f():\n    t.zeros(3)\n    t = other",
    "import torch\nitems = [torch.zeros(3) for torch in backends]",
    "import torch\nfor torch in backends:\n    torch.zeros(3)",
    "import torch\nfn = lambda torch: torch.zeros(3)",
])
def test_lexical_shadowing_blocks_false_tensor_creation(source: str) -> None:
    assert not any(op.kind == "tensor_creation" for op in analyze(source).operations)


def test_local_import_is_visible_only_inside_function() -> None:
    result = analyze("def f():\n    import torch as t\n    return t.zeros(3)\nt.zeros(4)")
    found = [op.evidence.line_start for op in result.operations
             if op.kind == "tensor_creation" and op.evidence is not None]
    assert found == [3]


def test_nested_loop_binding_is_resolved_in_order() -> None:
    result = analyze(
        "import torch\nfor batch in batches:\n"
        "    opt = torch.optim.AdamW(params)\n    opt.step()"
    )
    assert any(op.kind == "parameter_update" for op in result.operations)


def test_conditional_reaching_producers() -> None:
    graph = NotebookAnalyzer.from_cells(["x = 1", "if flag:\n    x = 2", "y = x"]).dependency_graph()
    assert graph.parents(2) == (0, 1)
    assert [(e.producer_cell, e.consumer_cell) for e in graph.conditional_edges] == [(0, 2), (1, 2)]
    assert graph.redefinitions == ()
    assert "conditional_edges" in graph.to_dict()


def test_branch_does_not_read_sibling_branch_write() -> None:
    graph = NotebookAnalyzer.from_cells([
        "if flag:\n    x = 1\nelse:\n    y = x", "z = x",
    ]).dependency_graph()
    assert "x" in graph.nodes[0].unresolved_reads
    assert "x" in graph.nodes[1].unresolved_reads
    assert graph.parents(1) == (0,)


def test_loop_can_execute_zero_times() -> None:
    graph = NotebookAnalyzer.from_cells(["x = 1", "for i in items:\n    x = i", "y = x"]).dependency_graph()
    assert graph.parents(2) == (0, 1)


def test_both_branches_replace_old_producer() -> None:
    graph = NotebookAnalyzer.from_cells([
        "x = 1", "if flag:\n    x = 2\nelse:\n    x = 3", "y = x",
    ]).dependency_graph()
    assert graph.parents(2) == (1,)


@pytest.mark.parametrize("source", [
    "with torch.no_grad():\n    print('hello')\nmodel(inputs)",
    "model(inputs)\nmodel.eval()",
    "model.eval()\nmodel.train()\nmodel(inputs)",
    "if flag:\n    model.eval()\nelse:\n    model(inputs)",
    "def first():\n    model.eval()\ndef second():\n    model(inputs)",
])
def test_inference_requires_related_operations(source: str) -> None:
    assert analyze(source).inference is None


def test_inference_context_encloses_forward() -> None:
    result = analyze("model.eval()\nwith torch.no_grad():\n    model(inputs)")
    assert result.inference is not None and result.inference.gradient_tracking_disabled


@pytest.mark.parametrize("source", [
    "optimizer.step()\noptimizer.zero_grad()\nloss.backward()",
    "if flag:\n    optimizer.zero_grad()\n    loss.backward()\nelse:\n    optimizer.step()",
    "def first():\n    optimizer.zero_grad()\n    loss.backward()\ndef second():\n    optimizer.step()",
])
def test_training_requires_order_and_compatible_region(source: str) -> None:
    assert analyze(source).training_step is None


def test_custom_source_analyzer_runs_once() -> None:
    registry = SemanticRegistry()
    calls = []

    def plugin(parsed, imports, symbols):
        calls.append(parsed.statement_source)
        return SimpleNamespace(operations=[Operation("custom", "custom")], claims=[])

    registry.register("custom", plugin)
    result = analyze("x = 1\ny = 2", registry=registry)
    assert calls == ["x = 1\ny = 2"]
    assert sum(op.kind == "custom" for op in result.operations) == 1


def test_custom_statement_analyzer_observes_fragment_and_incoming_state() -> None:
    registry = SemanticRegistry()
    calls = []

    def plugin(parsed, imports, symbols):
        calls.append((parsed.statement_source, symbols.constants.get("x")))
        return SimpleNamespace(operations=[], claims=[])

    registry.register("custom", plugin, scope="statement")
    analyze("x = 1\ny = x", registry=registry)
    assert calls == [("x = 1", None), ("y = x", 1)]
