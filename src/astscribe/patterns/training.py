from __future__ import annotations

from astscribe.patterns.sites import OperationSites, precedes
from astscribe.sir import Operation, TrainingStep


def detect_training_step(
    operations: list[Operation], sites: OperationSites | None = None,
) -> TrainingStep | None:
    if sites is None:
        return None
    located = [
        (op, site) for op in operations if op.framework == "pytorch"
        if (site := sites.site(op)) is not None
    ]
    for update, update_site in located:
        if update.kind != "parameter_update":
            continue
        for backward, backward_site in located:
            if backward.kind != "backward_pass" or not precedes(backward_site, update_site):
                continue
            kinds = {
                op.kind for op, site in located
                if precedes(site, backward_site)
                and (op.kind != "gradient_reset" or op.subject == update.subject)
            }
            if not kinds.intersection({"gradient_reset", "forward_pass", "loss_computation"}):
                continue
            return TrainingStep(
                gradient_reset="gradient_reset" in kinds,
                forward_pass="forward_pass" in kinds,
                loss_computation="loss_computation" in kinds,
                backward_pass=True,
                parameter_update=True,
            )
    return None
