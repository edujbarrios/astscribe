"""Lexical, source-ordered binding snapshots for semantic visitors.

Only static bindings are tracked. Function bodies are inspected as potential
code, not as evidence of invocation; their state never leaks into the caller.
"""
from __future__ import annotations

import ast

from .bindings import collect_binding_effects
from .imports import ImportTable, update_import_table
from .symbols import SymbolTable, build_symbol_table

State = tuple[ImportTable, SymbolTable]


class _Declarations(ast.NodeVisitor):
    def __init__(self) -> None:
        self.external: set[str] = set()

    def visit_Global(self, node: ast.Global) -> None:
        self.external.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.external.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        pass

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        pass

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        pass


def _mask(state: State, names: set[str]) -> State:
    imports, symbols = state[0].copy(), state[1].copy()
    for name in names:
        # Keep ordinary parameter-name heuristics, but never inherit an
        # incompatible outer binding or a canonical framework name.
        if name in imports.aliases or name in {
            "torch", "torchvision", "torchaudio", "torchcodec", "torchmetrics",
            "transformers", "datasets", "peft",
        }:
            imports.shadowed.add(name)
        imports.aliases.pop(name, None)
        symbols.constants.pop(name, None)
        symbols.constructors.pop(name, None)
        symbols.constructor_arguments.pop(name, None)
        symbols.constructor_origins.pop(name, None)
    return imports, symbols


def _parameters(args: ast.arguments) -> set[str]:
    return {
        arg.arg for arg in (
            *args.posonlyargs, *args.args, *args.kwonlyargs,
            *([args.vararg] if args.vararg else []),
            *([args.kwarg] if args.kwarg else []),
        )
    }


def _target_names(target: ast.AST) -> set[str]:
    return {
        node.id for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }


class _ContextBuilder:
    def __init__(self, source: str, cell: int | None) -> None:
        self.source = source
        self.cell = cell
        self.contexts: dict[ast.AST, State] = {}

    def block(
        self, statements: list[ast.stmt], state: State, class_outer: State | None = None
    ) -> None:
        for stmt in statements:
            self.visit(stmt, state, class_outer)
            tree = ast.Module(body=[stmt], type_ignores=[])
            state = (
                update_import_table(tree, base=state[0]),
                build_symbol_table(
                    tree, state[0], base=state[1], source=self.source, cell=self.cell,
                ),
            )

    def visit(self, node: ast.AST, state: State, class_outer: State | None = None) -> None:
        self.contexts[node] = state
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            for child in ast.iter_child_nodes(node):
                if child not in node.body:
                    self.visit(child, state, class_outer)
            declarations = _Declarations()
            body = ast.Module(body=node.body, type_ignores=[])
            declarations.visit(body)
            local = set(collect_binding_effects(body).names) | _parameters(node.args)
            local -= declarations.external
            self.block(node.body, _mask(class_outer or state, local))
            return
        if isinstance(node, ast.Lambda):
            self.visit(node.args, state, class_outer)
            self.visit(node.body, _mask(class_outer or state, _parameters(node.args)))
            return
        if isinstance(node, ast.ClassDef):
            for child in ast.iter_child_nodes(node):
                if child not in node.body:
                    self.visit(child, state, class_outer)
            outer = class_outer or state
            self.block(node.body, outer, outer)
            return
        if isinstance(node, ast.For | ast.AsyncFor):
            self.visit(node.iter, state, class_outer)
            self.visit(node.target, state, class_outer)
            self.block(node.body, _mask(state, _target_names(node.target)), class_outer)
            self.block(node.orelse, _mask(state, set(collect_binding_effects(node).names)),
                       class_outer)
            return
        if isinstance(node, ast.If | ast.While):
            self.visit(node.test, state, class_outer)
            self.block(node.body, state, class_outer)
            self.block(node.orelse, state, class_outer)
            return
        if isinstance(node, ast.With | ast.AsyncWith):
            for item in node.items:
                self.visit(item, state, class_outer)
                if item.optional_vars is not None:
                    state = _mask(state, _target_names(item.optional_vars))
            self.block(node.body, state, class_outer)
            return
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            # The first iterable is evaluated in the enclosing scope; all
            # comprehension targets and remaining expressions are local.
            first, *rest = node.generators
            self.visit(first.iter, state, class_outer)
            current = _mask(class_outer or state, _target_names(first.target))
            self.contexts[first] = current
            self.visit(first.target, current)
            for condition in first.ifs:
                self.visit(condition, current)
            for generator in rest:
                self.visit(generator.iter, current)
                current = _mask(current, _target_names(generator.target))
                self.contexts[generator] = current
                self.visit(generator.target, current)
                for condition in generator.ifs:
                    self.visit(condition, current)
            if isinstance(node, ast.DictComp):
                self.visit(node.key, current)
                self.visit(node.value, current)
            else:
                self.visit(node.elt, current)
            return
        if isinstance(node, ast.ExceptHandler):
            if node.type is not None:
                self.visit(node.type, state, class_outer)
            self.block(node.body, _mask(state, {node.name} if node.name else set()), class_outer)
            return
        # try/except and match are deliberately conservative; their bodies
        # receive the incoming state, not bindings from a sibling branch.
        for child in ast.iter_child_nodes(node):
            self.visit(child, state, class_outer)


def scope_contexts(
    tree: ast.Module, imports: ImportTable, symbols: SymbolTable, *,
    source: str, cell: int | None,
) -> dict[ast.AST, State]:
    builder = _ContextBuilder(source, cell)
    state = (imports, symbols)
    builder.contexts[tree] = state
    builder.block(tree.body, state)
    return builder.contexts
