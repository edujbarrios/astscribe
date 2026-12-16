from __future__ import annotations

from collections.abc import Callable
from typing import Literal, Protocol, cast

from astscribe.parser import ImportTable, ParsedSource, SymbolTable
from astscribe.sir import Claim, Operation

from .datasets import analyze_datasets
from .multimodal import analyze_multimodal
from .peft import analyze_peft
from .pytorch import analyze_pytorch
from .pytorch_ecosystem import analyze_pytorch_ecosystem
from .pytorch_experiment import analyze_pytorch_experiment
from .pytorch_networks import analyze_pytorch_networks
from .pytorch_reproducibility import analyze_pytorch_reproducibility
from .torchaudio import analyze_torchaudio
from .torchcodec import analyze_torchcodec
from .torchmetrics import analyze_torchmetrics
from .torchvision import analyze_torchvision
from .transformers import analyze_transformers
from .transformers_models import analyze_transformers_models
from .transformers_quantization import analyze_transformers_quantization


class SemanticOutputProtocol(Protocol):
    operations: list[Operation]
    claims: list[Claim]


SemanticAnalyzer = Callable[
    [ParsedSource, ImportTable, SymbolTable],
    SemanticOutputProtocol,
]


class SemanticRegistry:
    def __init__(self) -> None:
        self._source_analyzers: set[tuple[str, int]] = set()
        self._analyzers: dict[str, list[SemanticAnalyzer]] = {
            "pytorch": [
                cast(SemanticAnalyzer, analyze_pytorch),
                cast(SemanticAnalyzer, analyze_pytorch_experiment),
                cast(SemanticAnalyzer, analyze_pytorch_ecosystem),
                cast(SemanticAnalyzer, analyze_pytorch_networks),
                cast(SemanticAnalyzer, analyze_pytorch_reproducibility),
            ],
            "transformers": [
                cast(SemanticAnalyzer, analyze_transformers),
                cast(SemanticAnalyzer, analyze_transformers_models),
                cast(SemanticAnalyzer, analyze_transformers_quantization),
            ],
            "datasets": [cast(SemanticAnalyzer, analyze_datasets)],
            "peft": [cast(SemanticAnalyzer, analyze_peft)],
            "multimodal": [cast(SemanticAnalyzer, analyze_multimodal)],
            "torchaudio": [cast(SemanticAnalyzer, analyze_torchaudio)],
            "torchcodec": [cast(SemanticAnalyzer, analyze_torchcodec)],
            "torchvision": [cast(SemanticAnalyzer, analyze_torchvision)],
            "torchmetrics": [cast(SemanticAnalyzer, analyze_torchmetrics)],
        }

    def register(
        self, framework: str, analyzer: SemanticAnalyzer, *,
        scope: Literal["source", "statement"] = "source",
    ) -> None:
        """Register an analyzer once per source (default) or per top-level statement.

        Source analyzers receive incoming bindings and a lexical contextual walk;
        statement analyzers receive bindings immediately before the statement.
        Both receive the complete source and original AST coordinates.
        """
        if not isinstance(framework, str) or not framework.strip():
            raise ValueError("framework must be a non-empty string.")
        if not callable(analyzer):
            raise TypeError("analyzer must be callable.")
        if scope not in {"source", "statement"}:
            raise ValueError("scope must be 'source' or 'statement'.")
        if any(existing is analyzer for existing in self._analyzers.get(framework, ())):
            raise ValueError("This analyzer is already registered for the framework.")
        self._analyzers.setdefault(framework, []).append(analyzer)
        if scope == "source":
            self._source_analyzers.add((framework, id(analyzer)))

    def is_source_analyzer(self, framework: str, analyzer: SemanticAnalyzer) -> bool:
        return (framework, id(analyzer)) in self._source_analyzers

    def analyzers(self) -> dict[str, tuple[SemanticAnalyzer, ...]]:
        return {
            framework: tuple(analyzers)
            for framework, analyzers in self._analyzers.items()
        }


DEFAULT_REGISTRY = SemanticRegistry()
