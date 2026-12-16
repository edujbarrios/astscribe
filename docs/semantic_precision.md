# Semantic precision and custom analyzers (0.15)

Semantic visitors now receive binding snapshots in AST context. Function and
class scopes do not leak local imports or constructor provenance into subsequent
notebook cells. Function bodies are inspected as potential code, not as evidence
that a function was actually called. Python dynamic dispatch, arbitrary calls,
branch feasibility and full global/nonlocal mutation semantics remain outside
the supported static analysis.

Procedure classification uses source coordinates and compatible execution
regions. A gradient context must enclose the forward call; a model-mode change
must precede the forward call on the same named receiver. Training requires
backward before parameter update and a preceding supporting operation; reset
evidence must refer to the updated optimizer. These are structural correlations,
not proof that tensors, parameters or gradients are connected at runtime.

## Custom analyzers

```python
import ast
from types import SimpleNamespace
from astscribe import SemanticRegistry, analyze
from astscribe.sir import Operation

def custom(parsed, imports, symbols):
    operations = []
    for node, node_imports, node_symbols in parsed.contextual_nodes(imports, symbols):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node_imports.resolve_name(node.func.id) == "my_library.run":
                operations.append(Operation("custom_run", "my_library"))
    return SimpleNamespace(operations=operations, claims=[])

registry = SemanticRegistry()
registry.register("my_library", custom)
result = analyze("from my_library import run\nrun()", registry=registry)
```

By default custom analyzers are invoked once for each analyzed source or cell.
Pass `scope="statement"` to opt into one invocation per top-level statement,
with incoming bindings for that statement. `parsed.source` always contains the
full original source, `parsed.statement_source` contains the current fragment,
and AST coordinates are original. Treat AST nodes, contextual snapshots and
incoming symbol/import tables as read-only. Emit evidence for each observation.
Duplicate registrations of the same callable for a framework are rejected.

Built-in analyzers retain their statement-level invocation and now use lexical
contextual traversal. This change avoids the former accidental repetition of
source-wide custom operations for every unrelated statement.
