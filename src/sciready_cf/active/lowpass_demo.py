"""One-command public CPU workflow: candidate, evidence, certificate, reuse/rerun."""
import argparse
import json
from pathlib import Path

import numpy as np

from .external_workflows import Case
from .io import write
from . import lowpass


def run(output, *, defect='none', seed=42):
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError('demo_output_must_be_empty')
    output.mkdir(parents=True, exist_ok=True)
    request = lowpass.prepare_sources(output / 'sources', {
        'length': 512, 'window_length': 256, 'samplerate': 5000, 'cutoff': 600,
        'frequencies': [440, 800, 1000, 2000], 'seed': seed})
    case = Case('lowpass', output / 'candidate', output / 'sources', request)
    lowpass.rerun(case, case.bundle, method='fft', precision='single')
    if defect == 'numeric':
        values = np.load(case.bundle / 'filtered.npy', allow_pickle=False)
        values[10] += .1
        np.save(case.bundle / 'filtered.npy', values, allow_pickle=False)
    elif defect != 'none':
        raise ValueError('unknown_demo_defect')
    decision, context = lowpass.audit(case, 'CAV-Plan', budget=8, return_context=True)
    write(output / 'certificate.json', {'request': request, 'observations': decision['observations'],
                                        'decision': decision['decision'], 'verification': decision['certificate']})
    if decision['decision'] == 'accept':
        consumed = lowpass.consume(case, context)
        action = 'certified_reuse'
        native = None
    else:
        native = lowpass.rerun(case, output / 'rerun')
        produced = Case('lowpass', output / 'rerun', case.sources, request)
        if not lowpass.reference(produced)['valid']:
            raise ValueError('rerun_invalid')
        consumed = lowpass.consume(produced)
        action = 'native_rerun'
    report = {'action': action, 'audit': decision, 'downstream': consumed, 'native': native,
              'output': str(output), 'engine_execution': False,
              'policy': 'eight-action verification budget; economic comparisons are in the frozen study',
              'source': 'https://doi.org/10.5281/zenodo.6999896'}
    write(output / 'run.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--defect', choices=['none', 'numeric'], default='none')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    report = run(args.output, defect=args.defect, seed=args.seed)
    print(json.dumps({k: report[k] for k in ('action', 'output', 'engine_execution', 'downstream')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
