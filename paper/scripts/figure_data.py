"""Rebuild manuscript figures from frozen records. Run at repository root.

No fitted quantities or new experiments. Exported TSVs are the plotted values.
Figures use the measured elsarticle 5p textwidth, 522 TeX pt (72.27 pt/in).
"""
from pathlib import Path
from collections import defaultdict
import csv, json, sys, statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
PAPER=ROOT/'paper'; DATA=PAPER/'figure-data'; FIG=PAPER/'figures'
DATA.mkdir(exist_ok=True);FIG.mkdir(exist_ok=True)
CORE=ROOT/'runs/active/fgcs-submission-core-20261024'
OLD=ROOT/'runs/active/fgcs-paper-ready-20261024'
WIDTH=522/72.27
LABELS={'CAV-Plan':'CAV-Plan','static':'Model static','static_select':'Development static','EC2':'EC2','full_audit':'Fixed audit','always_rerun':'Native rerun'}
def read(p): return json.loads(p.read_text(encoding='utf8'))
def rows(p):
 with p.open(encoding='utf8') as f:
  for s in f: yield json.loads(s)
def tsv(p):
 with p.open(encoding='utf8',newline='') as f:return list(csv.DictReader(f,delimiter='\t'))
def table(name,values):
 with (DATA/name).open('w',encoding='utf8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(values[0]),delimiter='\t');w.writeheader();w.writerows(values)
def save(fig,name,sources,transform,seed='No random jitter; bootstrap intervals from frozen report seed 20261030'):
 for fmt in ('pdf','svg'):
  fig.savefig(FIG/(name+'.'+fmt),dpi=300,bbox_inches=None,facecolor='white')
 manifest={'figure':name,'sources':sources,'transformation':transform,'width_in':WIDTH,'height_in':float(fig.get_figheight()),'font_pt':8,'font_family':'DejaVu Sans','font_sizes_pt':{'ticks_legends_notes':8,'axis_and_node_labels':9,'panel_titles':9.5,'panel_letters':10.5},'seed':seed, 'formats':['PDF vector, embedded TrueType','SVG editable text, DejaVu Sans']}
 (FIG/(name+'.provenance.json')).write_text(json.dumps(manifest,indent=2),encoding='utf8');plt.close(fig)
def budget_data():
 path=DATA/'fig02-budget-curves.tsv'
 if path.exists() and '--refresh-core' not in sys.argv: return tsv(path)
 labels={r['task_id']:r for r in read(ROOT/'data/active/main/private/labels.json') if r['split']=='evaluate'}
 acc=defaultdict(lambda:[0,0]);counts=defaultdict(int)
 for metric,path,methods in [('unit',ROOT/'runs/active/formal-20261023/main.jsonl',('CAV-Plan','EC2','static')),('cost',ROOT/'runs/active/formal-20261023/cost-budget.jsonl',('CAV-Plan','EC2','static')),(None,CORE/'main-static.jsonl',('static',))]:
  for r in rows(path):
   if r['method'] not in methods: continue
   lab=labels[r['task_id']];m='static_select' if metric is not None and r['method']=='static' else r['method'];kind=metric or r['metric']
   key=kind,m,r['budget_index'],lab['source'],lab['entity'];acc[key][0]+=r['decision'] in ('accept','reject');acc[key][1]+=1;counts[kind,m]+=1
  print('Read budget records:',path.name,flush=True)
 assert sum(counts.values())==221184
 bysource=defaultdict(list)
 for (kind,m,b,s,e),(yes,n) in acc.items():bysource[kind,m,b,s].append(yes/n)
 out=[]
 for kind in ('unit','cost'):
  for m in ('CAV-Plan','static','static_select','EC2'):
   for b in range(9):
    means={s:st.mean(bysource[kind,m,b,s]) for s in ('H01','H02','H03','H04')}
    out.append(dict(metric=kind,method=m,budget_index=b,x=b if kind=='unit' else b/8,coverage=st.mean(means[s] for s in ('H01','H02','H03')),**means))
 report=read(CORE/'main-comparison.json')
 for r in report['summary']:
  vals=[v['coverage'] for v in out if v['metric']==r['metric'] and v['method']==r['method']]
  assert abs(np.trapezoid(vals,dx=1/8)-r['primary_source_equal_auc'])<1e-12
 table('fig02-budget-curves.tsv',out);return out
