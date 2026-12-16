from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

from .imports import ImportTable
from .symbols import SymbolTable


@dataclass(frozen=True)
class ParsedSource:
    source: str
    tree: ast.Module
    lines: tuple[str, ...]
    cell: int | None = None
    contexts: Mapping[ast.AST, tuple[ImportTable, SymbolTable]] = field(
        default_factory=dict, repr=False, compare=False
    )

    @property
    def statement_source(self) -> str:
        """Source of the statements in this AST fragment, in original coordinates."""
        return "\n".join(self.source_segment(node) for node in self.tree.body)

    def contextual_nodes(
        self, imports: ImportTable, symbols: SymbolTable
    ) -> Iterator[tuple[ast.AST, ImportTable, SymbolTable]]:
        """Walk nodes in the existing order with their lexical binding snapshots."""
        for node in ast.walk(self.tree):
            node_imports, node_symbols = self.contexts.get(node, (imports, symbols))
            yield node, node_imports, node_symbols

    def source_segment(self, node: ast.AST) -> str:
        return ast.get_source_segment(self.source, node) or ""


def parse_source(source: str, *, cell: int | None = None) -> ParsedSource:
    return ParsedSource(
        source=source,
        tree=ast.parse(source),
        lines=tuple(source.splitlines()),
        cell=cell,
    )
