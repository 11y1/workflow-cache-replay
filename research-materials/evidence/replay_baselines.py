"""Full-matrix time ratios and measured share of certified-reuse time spent in replay."""
from collections import defaultdict
from pathlib import Path
from statistics import mean

from replay_price import read_inputs


def full_matrix(path):
    groups = defaultdict(lambda: defaultdict(list))
    for (profile, context, entity, _), jobs in read_inputs(path).items():
        times = groups[profile, context, entity]
        for policy in ('CAV-Plan', 'omit_replay', 'always_rerun'):
            times[policy].append(jobs[policy]['wall_s'])
        if jobs['omit_replay']['reused']:
            times['replay'].append(jobs['omit_replay']['audit']['certificate']['wall_s'])
        if jobs['CAV-Plan']['reused']:
            raise ValueError('The fully priced policy used a candidate in this matrix')
    cells = defaultdict(lambda: defaultdict(list))
    switched_entities = set()
    for (profile, context, entity), times in groups.items():
        cell = cells[profile, context]
        for policy in ('CAV-Plan', 'omit_replay'):
            if len(times[policy]) != 3 or len(times['always_rerun']) != 3:
                raise ValueError('Expected three technical repeats per input and policy')
            cell[policy].append(mean(times[policy]) / mean(times['always_rerun']))
        if 'replay' in times:
            if len(times['replay']) != 3:
                raise ValueError('A different route was taken across repeats')
            cell['replay'].append(mean(times['replay']) / mean(times['omit_replay']))
            switched_entities.add(entity)
    if len(cells) != 12 or any(len(vals['CAV-Plan']) != 4 for vals in cells.values()):
        raise ValueError('Incomplete layout/context cells')
    replay_shares = [mean(v['replay']) for v in cells.values() if 'replay' in v]
    return (mean(mean(v['CAV-Plan']) for v in cells.values()), mean(mean(v['omit_replay']) for v in cells.values()),
            min(replay_shares), max(replay_shares), len(switched_entities), sum(len(v.get('replay',[])) for v in cells.values()))


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    print('run\tpriced/native\tzero/native\tmin_replay_share\tmax_replay_share\tswitched_inputs\tswitched_input_contexts')
    for name in ('replay-price-jobs','convolution-rerun-a','convolution-rerun-b'):
        priced, zero, lo, hi, n, nc = full_matrix(here/(name+'.jsonl.gz'))
        print(f'{name}\t{priced:.5f}\t{zero:.5f}\t{lo:.5f}\t{hi:.5f}\t{n}\t{nc}')
