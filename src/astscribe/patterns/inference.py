from __future__ import annotations

from astscribe.patterns.sites import OperationSites, encloses, precedes
from astscribe.sir import InferenceProcedure, Operation


def detect_inference(
    operations: list[Operation], sites: OperationSites | None = None,
) -> InferenceProcedure | None:
    if sites is None:
        # Legacy callers without source coordinates cannot establish correlation.
        return None
    located = [
        (op, site) for op in operations if op.framework == "pytorch"
        if (site := sites.site(op)) is not None
    ]
    for forward, forward_site in located:
        if forward.kind != "forward_pass":
            continue
        modes = [
            (op, site) for op, site in located
            if op.kind in {"evaluation_mode", "training_mode"}
            and op.subject == forward.subject and precedes(site, forward_site)
        ]
        last = max(modes, key=lambda pair: pair[1].position, default=None)
        evaluation = last is not None and last[0].kind == "evaluation_mode"
        contexts = {
            op.kind for op, site in located if encloses(site, forward_site)
        }
        inference_mode = "inference_mode" in contexts
        no_grad = "gradient_tracking_disabled" in contexts or inference_mode
        if evaluation or no_grad:
            return InferenceProcedure(
                evaluation_mode=evaluation,
                gradient_tracking_disabled=no_grad,
                inference_mode=inference_mode,
                forward_pass=True,
            )
    return None
