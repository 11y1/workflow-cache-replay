"""Export complete supplementary matrices from archived records without changing them."""
from pathlib import Path
import json,csv
ROOT=Path(__file__).resolve().parents[2];PAPER=ROOT/'paper';OUT=PAPER/'supplementary-data';OUT.mkdir(exist_ok=True)
CORE=ROOT/'runs/active/fgcs-submission-core-20261024';OLD=ROOT/'runs/active/fgcs-paper-ready-20261024'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(l) for l in p.read_text(encoding='utf8').splitlines()]
def tsv(name,records):
 with (OUT/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(records[0]),delimiter='\t');w.writeheader();w.writerows(records)
def esc(s):return str(s).replace('_',r'\_').replace('&',r'\&').replace('%',r'\%')
def latex(name,heads,records,fmt):
 lines=[r'\begin{tabular}{'+fmt+'}',r'\toprule',' & '.join(heads)+r' \\',r'\midrule']+[' & '.join(esc(x) for x in r)+r' \\' for r in records]+[r'\bottomrule',r'\end{tabular}']
 (PAPER/'tables'/name).write_text('\n'.join(lines),encoding='utf8')
samples=read(CORE/'inputs.json')['samples'];records=[]
for s in samples:
 for f in s['files']:records.append(dict(accession=s['accession'],partition=s['partition'],biosample=s['metadata']['sample_accession'],project=s['metadata']['study_accession'],pairs=s['pairs'],**f))
tsv('input-files.tsv',records)
latex('inputs.tex',['Role','Run accession','BioSample','Project','Read pairs'],[[s['partition'],s['accession'],s['metadata']['sample_accession'],s['metadata']['study_accession'],f"{s['pairs']:,}"] for s in samples],'llllr')
old=read(OLD/'report/summary.json');tsv('old-operation-summary.tsv',old['operations']['summary'])
sens=rows(OLD/'sensitivity.jsonl');flat=[]
for r in sens:
 flat.append({k:r[k] for k in ['profile','assumed_prior','true_prior','cost_factor','rerun_factor','oracle_cost','always_rerun_cost']}|{'cav_true_cost':r['modeled_true_costs']['CAV-Plan'],'static_true_cost':r['modeled_true_costs']['static']})
tsv('sensitivity-all-270.tsv',flat)
layout=old['diagnostics']['layout_costs'];tsv('layout-costs.tsv',layout)
diag=read(OLD/'diagnostics.json');(OUT/'scaling-full.json').write_text(json.dumps(diag['scaling'],indent=2),encoding='utf8')
tsv('certificate-error-by-input.tsv',diag['certificate_errors'])
jobs=rows(CORE/'sapporo-jobs.jsonl')
tsv('sapporo-jobs.tsv',[{k:r.get(k) for k in ['entity','accession','study','pairs','cache','variant','method','wall_s','reused','status']}|{'planning_s':(r.get('audit') or {}).get('planning_s',0),'certificate_s':((r.get('audit') or {}).get('certificate') or {}).get('wall_s',0),'native_s':(r.get('native') or {}).get('wall_s',0)} for r in jobs])
print('Exported supplementary matrices:',len(jobs),'jobs,',len(sens),'sensitivity configurations,',len(records),'input files.')
