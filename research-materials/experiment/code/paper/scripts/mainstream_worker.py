"""Actual lowpass producer and consumer for Nextflow/Pegasus controls."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from sciready_cf.active import lowpass
from sciready_cf.active.external_workflows import Case


def run(operation, request, bundle, receipt, mode='native', sources=None):
    row = json.loads(Path(request).read_text())
    case = Case('lowpass', Path(bundle), Path(sources or row['sources']), row['request'])
    start = time.perf_counter()
    result = dict(entity=row['entity'], operation=operation, mode=mode)
    if operation == 'produce':
        result['producer'] = lowpass.rerun(case, case.bundle, method='fft', precision='single')
    elif operation == 'consume':
        context = None
        if mode in ('contract', 'adaptive'):
            audit, context = lowpass.audit(case, 'CAV-Plan' if mode == 'adaptive' else 'full_audit', budget=7, return_context=True)
            result['audit'] = audit
            if audit['decision'] != 'accept':
                replacement = Path(receipt).parent / (Path(receipt).stem+'-replacement')
                result['recomputed'] = lowpass.rerun(case, replacement, method='fft', precision='single')
                case = Case('lowpass', replacement, case.sources, case.request)
                context = None
        result['consumption'] = lowpass.consume(case, context)
    else:
        raise ValueError(operation)
    result['worker_s'] = time.perf_counter()-start
    Path(receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(receipt).write_text(json.dumps(result, allow_nan=False), encoding='utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['produce', 'consume'])
    parser.add_argument('request')
    parser.add_argument('bundle')
    parser.add_argument('receipt')
    parser.add_argument('--mode', default='native', choices=['native', 'contract', 'adaptive'])
    parser.add_argument('--sources')
    run(**vars(parser.parse_args()))
