"""Publication tables for the independently logged comparator extension."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'paper'


def budget():
    with (PAPER / 'figure-data/core-budget-specific-curves.tsv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f, delimiter='\t'))
    lines = [r'\begin{tabular}{@{}llrrrrr@{}}', r'\toprule',
             r'Grid & Allowance & Coverage (\%) & Checks C / F & Cost C / F (ms) & Fewer C & Fewer F \\', r'\midrule']
    for i, r in enumerate(rows):
        if i == 9:
            lines.append(r'\midrule')
        b = int(r['budget_index'])
        allowance = str(b) if r['metric'] == 'unit' else f'{b}/8'
        grid = ('Actions' if i == 0 else 'Cost fraction' if i == 9 else '')
        checks = f"{float(r['mean_cav_actions']):.3f} / {float(r['mean_fixed_actions']):.3f}"
        cost = f"{1000*float(r['mean_cav_estimated_cost']):.3f} / {1000*float(r['mean_fixed_estimated_cost']):.3f}"
        lines.append(f"{grid} & {allowance} & {100*float(r['fixed_coverage']):.2f} & {checks} & {cost} & {r['cav_fewer_actions']} & {r['static_fewer_actions']} " + r'\\')
    lines.extend([r'\bottomrule', r'\end{tabular}'])
    (PAPER / 'tables/core-budget-specific.tex').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def assertions():
    with (PAPER/'supplementary-data/nf-test-summary.tsv').open(encoding='utf-8') as f:
        rows={(r['family'],r['variant']):r for r in csv.DictReader(f,delimiter='\t')}
    frozen=json.loads((ROOT/'runs/active/fgcs-paper-ready-20261024/variant-validation.json').read_text())['rows']
    names=[('pointwise_double','Direct / double'),('pointwise_single','Direct / single'),
           ('fft_double','FFT / double'),('fft_single','FFT / single'),('bad_parameters','Wrong parameters'),
           ('bad_source_binding','Wrong source binding'),('bad_numeric','Numerical violation'),('bad_shape','Wrong output layout')]
    lines=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
           r'Candidate & CAV accept & CAV reject & One reference & Per configuration & Content accept \\',r'\midrule']
    for variant,label in names:
        r=rows['lowpass',variant]
        original=[x for x in frozen if x['variant']==variant]
        assert len(original)==12
        accept=sum(x['audit']['decision']=='accept' for x in original)
        reject=sum(x['audit']['decision']=='reject' for x in original)
        assert accept==int(r['content_accept']) and reject==int(r['content_reject'])
        lines.append(f"{label} & {accept} & {reject} & {r['single_reference_matches']} & {r['configuration_matches']} & {r['content_accept']} " + r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (PAPER/'tables/variants.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'\begin{tabular}{@{}lrrrrr@{}}',r'\toprule',
           r'Sapporo candidate & Cases & Snapshot matches & Accept & Reject & Unavailable \\',r'\midrule']
    for variant,label in [('clean','Valid'),('bad_binding','Recipe mismatch'),('omitted_pair','Omitted pair'),('missing_invocation','Missing invocation')]:
        r=rows['sapporo',variant]
        assert r['single_reference_matches']==r['configuration_matches']
        lines.append(f"{label} & {r['cases']} & {r['configuration_matches']} & {r['content_accept']} & {r['content_reject']} & {r['content_defer']} " + r'\\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (PAPER/'tables/nf-test-sapporo.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


def cache_comparison():
    def number(value):
        short=f'{value:.3g}'
        return f'{float(short):.0f}' if value>=1000 else short
    def data(name):
        with (PAPER/'supplementary-data'/name).open(encoding='utf-8') as f:
            return list(csv.DictReader(f,delimiter='\t'))
    comparisons=data('comparator-paired-ratios.tsv')
    timings=data('comparator-absolute-times.tsv')
    registration=data('comparator-registration.tsv')
    for scope in ('valid','violating'):
        def variant(family):
            return ('clean' if scope=='valid' else 'bad_binding') if family=='sapporo' else ('fft_single' if scope=='valid' else 'bad_source_binding')
        lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
               r'Policy & Sapporo cold & Sapporo preloaded & Lowpass cold & Lowpass preloaded \\',r'\midrule']
        for method,label in [('CAV-Plan','CAV-Plan'),('static','Model static'),('full_audit','Fixed audit'),
                             ('LabChain','LabChain + audit'),('Consist','Consist + audit')]:
            cells=[]
            for family in ('sapporo','lowpass'):
                for cache in ('cold','warm_inputs'):
                    row=next(r for r in comparisons if (r['family'],r['variant'],r['cache'],r['method'],r['comparator'])==
                              (family,variant(family),cache,method,'always_rerun'))
                    cells.append(f"{float(row['mean_paired_ratio']):.3g} [{float(row['lower']):.3g}, {float(row['upper']):.3g}]")
            lines.append(label+' & '+' & '.join(cells)+r' \\')
        lines.append(r'\midrule')
        cells=[]
        for family in ('sapporo','lowpass'):
            for cache in ('cold','warm_inputs'):
                row=next(r for r in timings if (r['family'],r['variant'],r['cache'],r['method'])==
                          (family,variant(family),cache,'always_rerun'))
                scale=1 if family=='sapporo' else 1000
                unit='s' if family=='sapporo' else 'ms'
                cells.append(f"{scale*float(row['mean_wall_s']):.3f} {unit}")
        lines.append('Native mean time & '+' & '.join(cells)+r' \\')
        lines.extend([r'\bottomrule',r'\end{tabular}'])
        (PAPER/f'tables/cache-{scope}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        lines=[r'\begin{tabular}{@{}lrrrr@{}}',r'\toprule',
               r'Policy & Sapporo cold (s) & Preloaded (s) & Lowpass cold (ms) & Preloaded (ms) \\',r'\midrule']
        for method,label in [('CAV-Plan','CAV-Plan'),('static','Model static'),('full_audit','Fixed audit'),
                             ('LabChain','LabChain + audit'),('Consist','Consist + audit'),('always_rerun','Native rerun')]:
            cells=[]
            for family in ('sapporo','lowpass'):
                for cache in ('cold','warm_inputs'):
                    row=next(r for r in timings if (r['family'],r['variant'],r['cache'],r['method'])==
                              (family,variant(family),cache,method))
                    scale=1 if family=='sapporo' else 1000
                    middle,lower,upper=[number(scale*float(row[k])) for k in ('mean_wall_s','lower_s','upper_s')]
                    cells.append(f'{middle} [{lower}, {upper}]')
            lines.append(label+' & '+' & '.join(cells)+r' \\')
        lines.extend([r'\bottomrule',r'\end{tabular}'])
        (PAPER/f'tables/cache-absolute-{scope}.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    lines=[r'\begin{tabular}{@{}lllrr@{}}',r'\toprule',
           r'Family & Candidate & Cache & Startup (s) & Registration (s) \\',r'\midrule']
    for family in ('sapporo','lowpass'):
        variants=('clean','bad_binding') if family=='sapporo' else ('fft_single','bad_source_binding')
        for variant in variants:
            for method in ('LabChain','Consist'):
                rows=[r for r in registration if (r['family'],r['variant'],r['method'])==(family,variant,method)]
                assert len(rows)==(6 if family=='sapporo' else 12)
                cells=[f"{sum(float(r[k]) for r in rows)/len(rows):.3f}" for k in ('startup_s','registration_s')]
                label='Valid' if variant in ('clean','fft_single') else 'Binding violation'
                lines.append(f"{family.capitalize()} & {label} & {method} & "+' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (PAPER/'tables/cache-registration.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    probes=data('comparator-native-cache.tsv')
    lines=[r'\begin{tabular}{@{}llllrrr@{}}',r'\toprule',
           r'Family & Candidate & Context & Cache & Hits / probes & Lookup (s) & Total (s) \\',r'\midrule']
    for family in ('sapporo','lowpass'):
        variants=('clean','bad_binding') if family=='sapporo' else ('fft_single','bad_source_binding')
        for variant in variants:
            for cache in ('cold','warm_inputs'):
                for method in ('LabChain','Consist'):
                    rows=[r for r in probes if (r['family'],r['variant'],r['cache'],r['method'])==
                          (family,variant,cache,method)]
                    assert len(rows)==(18 if family=='sapporo' else 36)
                    hits=sum(r['hit']=='True' for r in rows)
                    cells=[f"{sum(float(r[k]) for r in rows)/len(rows):.3f}"
                           for k in ('lookup_s','resolve_and_consume_s')]
                    label='Valid' if variant in ('clean','fft_single') else 'Binding violation'
                    context='Cold' if cache=='cold' else 'Preloaded'
                    lines.append(f"{family.capitalize()} & {label} & {context} & {method} & {hits} / {len(rows)} & "+
                                 ' & '.join(cells)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}'])
    (PAPER/'tables/cache-native-probes.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    budget()
    assertions()
    if (PAPER/'supplementary-data/comparator-paired-ratios.tsv').exists():
        cache_comparison()
