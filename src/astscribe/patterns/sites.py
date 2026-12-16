"""Correlate source-backed operations without interpreting notebook code."""
from __future__ import annotations

import ast
from dataclasses import dataclass

from astscribe.sir import Operation


@dataclass(frozen=True)
class Site:
    node: ast.AST
    region: tuple[tuple[ast.AST, str], ...]
    contexts: tuple[ast.With | ast.AsyncWith, ...]

    @property
    def position(self) -> tuple[int, int]:
        return (getattr(self.node, "lineno", 0), getattr(self.node, "col_offset", 0))


class OperationSites:
    def __init__(self, tree: ast.Module, source: str) -> None:
        self._index: dict[tuple[int, int, str], list[Site]] = {}
        self._source = source
        self._walk(tree, (), ())

    def _walk(
        self, node: ast.AST, region: tuple[tuple[ast.AST, str], ...],
        contexts: tuple[ast.With | ast.AsyncWith, ...],
    ) -> None:
        if isinstance(node, ast.Call):
            key = (node.lineno, node.end_lineno or node.lineno,
                   ast.get_source_segment(self._source, node) or "")
            self._index.setdefault(key, []).append(Site(node, region, contexts))
        for field, value in ast.iter_fields(node):
            children = value if isinstance(value, list) else [value]
            for child in children:
                if not isinstance(child, ast.AST):
                    continue
                child_region = region
                child_contexts = contexts
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                    if field == "body":
                        child_region = (*region, (node, field))
                        child_contexts = ()
                elif isinstance(node, ast.Lambda) and field == "body":
                    child_region = (*region, (node, field))
                    child_contexts = ()
                elif isinstance(node, ast.If | ast.For | ast.AsyncFor | ast.While |
                                ast.Try | ast.ExceptHandler | ast.Match) or (
                    type(node).__name__ in {"TryStar", "match_case"}
                ):
                    if field in {"body", "orelse", "handlers", "finalbody", "cases"}:
                        child_region = (*region, (node, field))
                        if field in {"handlers", "cases"}:
                            child_region = (*child_region, (child, "alternative"))
                elif isinstance(node, ast.With | ast.AsyncWith) and field == "body":
                    child_contexts = (*contexts, node)
                self._walk(child, child_region, child_contexts)

    def site(self, operation: Operation) -> Site | None:
        ev = operation.evidence
        if ev is None or ev.line_start is None:
            return None
        candidates = self._index.get((ev.line_start, ev.line_end or ev.line_start, ev.source), [])
        return candidates[0] if len(candidates) == 1 else None


def precedes(left: Site, right: Site) -> bool:
    """A preceding observation in the same execution region or an enclosing one."""
    if left.position >= right.position:
        return False
    if left.region != right.region[:len(left.region)]:
        return False
    # Do not carry state across definitions into a deferred function body.
    return not any(isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda |
                              ast.ClassDef) for node, _ in right.region[len(left.region):])


def encloses(context: Site, operation: Site) -> bool:
    return any(
        item.context_expr is context.node
        for manager in operation.contexts for item in manager.items
    )
