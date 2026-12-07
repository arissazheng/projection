"""Offline matched edit replay. Static visual labels are not physical lift outcomes."""
import argparse
import asyncio
import csv
import json
from pathlib import Path

from rgbd_graspnet_replay import prepare
from room_explorer import contact_patch, support_ray_pilot
from room_explorer.carry_replay import carried
from room_explorer.support_review import preview_move, resolve_move
from room_explorer.thin_support_pilot import capture_case, local_graph


def tum_cases(root, spec):
    views = support_ray_pilot.inputs(root)
    for case in spec['cases']:
        _, boxes, points, _, origin, witnesses = capture_case(root, case, spec, views)
        truth = {'desk': None, **{obj['id']: obj['parent'] for obj in case['objects']}}
        labels = {m: {o: o in carried(m, truth) for o in truth if o != m} for m in truth}
        yield f"tum:{case['id']}", 'development_visual_graph', boxes, points, contact_patch.verifier(origin, witnesses), labels


def graspnet_cases(root, specs):
    for spec in specs:
        checks, points, boxes, assess, _ = prepare(root, spec)
        if sum(check['passed'] for check in checks) < 2:
            raise ValueError(f"Insufficient qualified views for {spec['scene']}")
        labels = {}
        for pair in spec['pairs']:
            if pair['follows'] is not None:
                labels.setdefault(pair['move'], {})[pair['target']] = pair['follows']
        yield f"graspnet:{spec['scene']}", 'partial_static_visual_labels', boxes, points, assess, labels


def score_case(scene, scope, boxes, points, assess, labels):
    baseline, gate_edges = local_graph(boxes, points)
    veto, diagnostics = local_graph(boxes, points, verify_patch=assess)
    gate = {(edge['child'], edge['candidate']) for edge in gate_edges if edge['eligible']}
    for moved, truth in sorted(labels.items()):
        expected = {obj for obj, follows in truth.items() if follows}
        preview = preview_move(veto, diagnostics, moved)
        reviewable = preview.carried - resolve_move(veto, preview, {link.child: False for link in preview.review_links})
        known = set(truth)
        options = [('local_contact', carried(moved, baseline), 0, set()),
                   ('automatic_gap_veto', carried(moved, veto), 0, set()),
                   ('preserve_and_review_unanswered', resolve_move(veto, preview, {}), len(preview.review_links), reviewable)]
        assert options[-1][1] == options[-2][1]
        for method, prediction, prompts, addressable in options:
            scored = prediction & known
            unintended = scored - expected
            yield dict(scene=scene, label_scope=scope, moved=moved, method=method,
                       labeled_targets=len(known), true_carries=len(expected), missed=len(expected - scored),
                       unintended=len(unintended), exact_on_labels=scored == expected,
                       unlabeled_predicted_carries=len(prediction - known), review_links=prompts,
                       review_can_remove_labeled_unintended=len(unintended & addressable),
                       direct_labeled_negatives_passing_local_gate=sum((obj, moved) in gate for obj in known - expected))


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tum', type=Path, required=True)
    p.add_argument('--graspnet', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--capture', action='store_true')
    args = p.parse_args()
    tum_spec = Path('examples/tum_carry_annotations.json')
    graspnet_spec = Path(__file__).with_name('rgbd_graspnet_visual_pairs.json')
    cases = list(tum_cases(args.tum, json.loads(tum_spec.read_text())))
    cases += list(graspnet_cases(args.graspnet, json.loads(graspnet_spec.read_text())))
    rows = [r for case in cases for r in score_case(*case)]
    with args.out.open('w', newline='') as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for scope in sorted({r['label_scope'] for r in rows}):
        for method in dict.fromkeys(r['method'] for r in rows):
            sub = [r for r in rows if r['label_scope'] == scope and r['method'] == method]
            print(scope, method, 'moves', len(sub), 'prompted moves', sum(r['review_links'] > 0 for r in sub),
                  {k: sum(r[k] for r in sub) for k in ('missed', 'unintended', 'review_links', 'direct_labeled_negatives_passing_local_gate')})
    if args.capture:
        import qualia
        receipt = await qualia.table('workshop-support-review-replay-v1', title='Offline editor review and carry errors').write(
            rows, row_ids=[':'.join(r[k] for k in ('scene', 'moved', 'method')) for r in rows])
        print(receipt['claim_id'], receipt['row_count'])


if __name__ == '__main__':
    asyncio.run(main())
