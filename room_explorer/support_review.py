"""Preview uncertain carried links without editing the frozen support graph."""
from dataclasses import dataclass
from typing import Mapping

from .carry_replay import carried


@dataclass(frozen=True, order=True)
class ReviewLink:
    child: str
    parent: str
    evidence: str


@dataclass(frozen=True)
class MovePreview:
    moved: str
    carried: frozenset[str]
    review_links: tuple[ReviewLink, ...]
    subtree_edges: tuple[tuple[str, str], ...]


def preview_move(parent_graph, evidence_rows, moved):
    """Use the same carry set as automatic replay; mark only links on that move."""
    if moved not in parent_graph:
        raise ValueError(f'Unknown moved object: {moved}')
    predicted = frozenset(carried(moved, parent_graph))
    states = {(row['child'], row['candidate']): row.get('state', 'unassessed')
              for row in evidence_rows}
    links = []
    for child in sorted(predicted):
        parent = parent_graph[child]
        state = states.get((child, parent), 'unassessed')
        if state == 'gap':
            raise ValueError(f'Frozen veto graph retained a gap edge: {child} -> {parent}')
        if state != 'contact':
            links.append(ReviewLink(child, parent, state))
    subtree = tuple((child, parent_graph[child]) for child in sorted(predicted))
    return MovePreview(moved, predicted, tuple(links), subtree)


def resolve_move(parent_graph, preview, choices: Mapping[str, bool]):
    """Apply explicit review choices to this move only; unspecified links stay."""
    reviewable = {link.child: link.parent for link in preview.review_links}
    if not choices.keys() <= reviewable.keys() or any(type(v) is not bool for v in choices.values()):
        raise ValueError('Choices must be booleans for reviewable children only')
    if (frozenset(carried(preview.moved, parent_graph)) != preview.carried or
            any(parent_graph.get(child) != parent for child, parent in preview.subtree_edges)):
        raise ValueError('Move review is stale; recompute its preview')
    edited = dict(parent_graph)
    for child, keep in choices.items():
        if not keep:
            edited[child] = None
    return frozenset(carried(preview.moved, edited))
