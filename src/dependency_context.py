"""Opt-in dependency-closed packing; dependencies must come from trusted metadata."""
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Optional


@dataclass(frozen=True)
class Selection:
    ids: tuple
    missing_required: tuple
    blocked: tuple
    tokens: int
    text: str


def select_context(
    lines: Mapping[str, str], dependencies: Mapping[str, Iterable[str]],
    required: Iterable[str], render: Callable[[tuple, tuple], str],
    count_tokens: Callable[[str], int], budget: int,
) -> Selection:
    """Greedy dependency closure in caller rank order, not global optimization.

    Unknown or inactive prerequisites block their dependents. Cycles are treated
    as atomic bundles. Required closures are attempted jointly before optional
    facts; infeasible obligations remain explicitly unresolved. Render must
    include the missing-required status and all fixed overhead.
    """
    order = tuple(lines)
    required = tuple(dict.fromkeys(required))
    deps = {k: tuple(v) for k, v in dependencies.items()}
    selected = set()
    blocked = set()

    def closure(root):
        seen, pending = set(), [root]
        while pending:
            node = pending.pop()
            if node in seen:
                continue
            if node not in lines:
                return None
            seen.add(node)
            pending.extend(deps.get(node, ()))
        return seen

    def snapshot(nodes):
        ids = tuple(k for k in order if k in nodes)
        missing = tuple(k for k in required if k not in nodes)
        text = render(ids, missing)
        return Selection(ids, missing, (), count_tokens(text), text)

    if budget < 0 or snapshot(set()).tokens > budget:
        raise ValueError("Budget cannot fit mandatory context/status overhead")

    closures = {k: closure(k) for k in dict.fromkeys(required + order)}
    blocked.update(k for k, value in closures.items() if value is None)
    mandatory = [closures[k] for k in required if closures[k] is not None]
    union = set().union(*mandatory)
    if snapshot(union).tokens <= budget:
        selected = union
    else:
        for k in required:
            group = closures[k]
            if group is not None and snapshot(selected | group).tokens <= budget:
                selected |= group
    for k in order:
        group = closures[k]
        if group is not None and snapshot(selected | group).tokens <= budget:
            selected |= group
    result = snapshot(selected)
    return Selection(result.ids, result.missing_required,
                     tuple(k for k in dict.fromkeys(required + order) if k in blocked),
                     result.tokens, result.text)
