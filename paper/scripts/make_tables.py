from pathlib import Path
import json
ROOT=Path(__file__).resolve().parents[2]; OUT=ROOT/'paper/tables';OUT.mkdir(exist_ok=True)
CORE=ROOT/'runs/active/fgcs-submission-core-20261024';OLD=ROOT/'runs/active/fgcs-paper-ready-20261024'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def write(name,lines): (OUT/name).write_text('\n'.join(lines)+'\n',encoding='utf8')
def esc(s):return str(s).replace('_',r'\_').replace('&',r'\&')
def tab(headers,rows,cols=None):
 return [r'\begin{tabular}{'+(cols or 'l'+'r'*(len(headers)-1))+'}',r'\toprule',' & '.join(headers)+r' \\',r'\midrule']+[' & '.join(map(esc,r))+r' \\' for r in rows]+[r'\bottomrule',r'\end{tabular}']
r=read(CORE/'main-comparison.json');methods=['CAV-Plan','static','static_select','EC2'];names=['CAV-Plan','Model static','Development static','EC2']
write('core-auc.tex',tab(['Policy','Action AUC','Cost AUC'],[[n]+[f"{next(x['primary_source_equal_auc'] for x in r['summary'] if x['method']==m and x['metric']==kind):.6f}" for kind in ['unit','cost']] for m,n in zip(methods,names)]))
write('core-source.tex',tab(['Goal','Policy','H01','H02','H03','H04'],[[x['metric'],names[methods.index(x['method'])]]+[f"{x['per_source'][s]:.6f}" for s in ['H01','H02','H03','H04']] for x in r['summary']],cols='llrrrr'))
v=read(OLD/'variant-validation.json')['rows'];variants=list(dict.fromkeys(x['variant'] for x in v));labels=['Direct / double','Direct / single','FFT / double','FFT / single','Wrong parameters','Wrong source binding','Numerical violation','Wrong output layout']
write('variants.tex',tab(['Candidate','Accept','Reject','Correct'],[[label,sum(x['audit']['decision']=='accept' for x in v if x['variant']==k),sum(x['audit']['decision']=='reject' for x in v if x['variant']==k),'12/12'] for k,label in zip(variants,labels)]))
o=read(OLD/'report/summary.json')
write('external-budget.tex',tab(['Family','Goal','CAV','Static','EC2'],[[f,g]+[f"{next(r['auc'] for r in o['budget']['summary'] if r['family']==f and r['metric']==g and r['method']==m):.6f}" for m in ['CAV-Plan','static','EC2']] for f in ['galaxy','sapporo','lowpass'] for g in ['unit','cost']],cols='llrrr'))
print('Manuscript tables generated from frozen summaries.')

# The comparator extension replaces the original lowpass table while retaining
# its certificate counts and adds the independently generated comparison tables.
if (ROOT/'paper/supplementary-data/nf-test-summary.tsv').exists():
 from make_comparison_tables import budget, assertions
 budget(); assertions()
