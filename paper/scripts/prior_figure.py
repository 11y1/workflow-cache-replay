"""Figure 8: fitted prior, root decision boundary and savings at fixed actual costs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics as st

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np

from figure_panels import axis,panel,journal_style,BLUE,RUST,TEAL,PURPLE,GRAY
import figure_data as d


def export(prior):
    dest=d.PAPER/'figure-data'
    for name in ('prior-savings','prior-thresholds'):
        (dest/('fig08-'+name+'.tsv')).write_bytes((prior/(name+'.tsv')).read_bytes())
    jobs=[json.loads(v) for v in (prior/'measured/jobs.jsonl').read_text('utf-8').splitlines()]
    assert len(jobs)==len({v['key'] for v in jobs})==90
    summary=[];detail=[]
    for family,n in [('sapporo',6),('lowpass',4)]:
        values=defaultdict(list)
        rows=[v for v in jobs if v['family']==family]
        for r in rows:
            values[r['entity'],r['mode']].append(r['wall_s'])
            assert r['status']=='completed' and r['expected_eligible']
        entities=sorted({r['entity'] for r in rows})
        assert len(entities)==n and all(len(x)==3 for x in values.values())
        references={r['entity']:r['consume']['value'] for r in rows if r['mode']=='native'}
        for row in rows:
            if row['reused']:
                assert row['correctness']['certificate_valid']
            else:
                assert row['correctness']['reference']['valid']
            reference=references[row['entity']]
            value=row['consume']['value']
            if family=='sapporo':
                assert value==reference
            else:
                assert value['length']==reference['length']
                assert all(abs(value[k]-reference[k])<=1e-5*max(1,abs(reference[k])) for k in ('mean_real','rms'))
        base=np.array([st.mean(values[e,'native']) for e in entities])
        indices=np.random.default_rng(20261120).integers(n,size=(10000,n))
        for mode in ('prior-.01','prior-.90'):
            times=np.array([st.mean(values[e,mode]) for e in entities])
            savings=100*(1-times/base)
            lo,hi=np.percentile(savings[indices].mean(axis=1),[2.5,97.5])
            summary.append(dict(family=family,inputs=n,assumed_prior=float(mode[6:]),native_mean_s=base.mean(),
                policy_mean_s=times.mean(),saving_percent=savings.mean(),lower=lo,upper=hi,
                reuses=sum(r['reused'] for r in rows if r['mode']==mode),jobs=3*n))
            for i,e in enumerate(entities):detail.append(dict(family=family,entity=e,method=mode,
                native_mean_s=base[i],policy_mean_s=times[i],saving_percent=savings[i]))
    for path,items in [(dest/'fig08-prior-measured.tsv',summary),(d.PAPER/'supplementary-data/prior-measured-by-input.tsv',detail)]:
        with path.open('w',encoding='utf-8',newline='') as f:
            wr=csv.DictWriter(f,fieldnames=list(items[0]),delimiter='\t')
            wr.writeheader();wr.writerows(items)
    return summary


@plt.rc_context(journal_style())
def draw():
    folder=d.PAPER/'figure-data'
    names=['fig08-prior-thresholds.tsv','fig08-prior-savings.tsv','fig08-prior-measured.tsv']
    switches,savings,measured=[d.tsv(folder/n) for n in names]
    groups={}
    for row in savings:
        key=tuple(row[k] for k in ('profile','assumed_prior','actual_prior','native_price_multiplier'))
        groups.setdefault(key,[]).append(float(row['saving_percent']))
    assert all(len(v)==2 and abs(v[0]-v[1])<1e-7 for v in groups.values())
    fig,axs=plt.subplots(2,2,figsize=(d.WIDTH,4.83))
    fig.subplots_adjust(left=.105,right=.978,bottom=.094,top=.90,wspace=.38,hspace=.73)
    a,b,c,e=axs.flat
    for ax in axs.flat:axis(ax)
    panel(a,'a','Cost threshold');panel(b,'b','Measured saving on valid inputs')
    panel(c,'c','Sequencing, calibrated prices');panel(e,'d','Lowpass, native estimate ×4')
    low='lowpass/n32768-w4096-f1'
    for profile,label,color,mark in [('sapporo','Sequencing',BLUE,'o'),(low,'Lowpass',RUST,'s')]:
        vals=[r for r in switches if r['method']=='CAV-Plan' and r['profile']==profile]
        x=[float(r['assumed_prior']) for r in vals]
        y=[float(r['switch_estimate']) for r in vals]
        a.plot(x,y,color=color,marker=mark,markersize=2.7,lw=1.15,label=label)
    a.set_yscale('log');a.set_ylim(.083,42)
    a.set_yticks([.1,1,10]);a.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
    a.axhline(1,ls=':',color=GRAY,lw=.9);a.set_ylabel('Native-cost multiplier')
    a.legend(loc='upper right',frameon=False,fontsize=8,handlelength=1.35,borderaxespad=.2)
    colors=(TEAL,BLUE,PURPLE)
    for ax,profile,factor in [(c,'sapporo',1.),(e,low,4.)]:
        for truth,col,marker in zip((.1,.5,.9),colors,('o','s','^')):
            vals=[r for r in savings if r['method']=='CAV-Plan' and r['profile']==profile
                  and float(r['native_price_multiplier'])==factor and float(r['actual_prior'])==truth]
            # The markers locate fitted priors. Break the line when the root action changes.
            starts=[0]+[i for i in range(1,len(vals)) if vals[i]['first']!=vals[i-1]['first']]+[len(vals)]
            for j,(first,last) in enumerate(zip(starts,starts[1:])):
                v=vals[first:last]
                ax.plot([float(r['assumed_prior']) for r in v],[float(r['saving_percent']) for r in v],
                        color=col,marker=marker,ms=2.6,lw=.95,label=f'{truth:.1f}' if j==0 else None)
        ax.axhline(0,color=GRAY,ls=':',lw=.8)
    for ax in (a,c,e):
        ax.set_xlim(-.02,1.02);ax.set_xticks([0,.25,.5,.75,1]);ax.set_xlabel('Assumed eligibility probability')
    c.set_ylabel('Expected saving (%)');e.set_ylabel('Expected saving (%)')
    c.set_ylim(-7,88);e.set_ylim(-63,7)
    c.legend(title='Actual eligibility',loc='center right',ncol=3,frameon=True,facecolor='white',
             edgecolor='none',framealpha=.92,handlelength=1.05,handletextpad=.3,columnspacing=.7,
             fontsize=8,title_fontsize=8,bbox_to_anchor=(1,.74))
    for r in measured:
        valid=r['family']=='sapporo';q=float(r['assumed_prior'])
        y=(1 if valid else 0)+(.11 if q<.1 else -.11)
        v=float(r['saving_percent']);lo=float(r['lower']);hi=float(r['upper'])
        b.errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt='o' if q<.1 else 's',ms=4,capsize=2.2,lw=1.05,
                   color=TEAL if q<.1 else RUST,label=f'Fitted {q:.2f}' if valid else None)
    b.set_xlim(-65,100);b.set_xticks([-50,0,50,100]);b.axvline(0,color=GRAY,ls=':',lw=.9)
    b.set_ylim(-.37,1.5);b.set_yticks([0,1],['Lowpass (4)','Seq. (6)'])
    b.set_xlabel('Complete-job time saving (%)')
    b.legend(loc='upper center',bbox_to_anchor=(.51,1.02),frameon=False,ncol=2,handlelength=1.,
             fontsize=8,handletextpad=.35,columnspacing=.9)
    d.save(fig,'fig08-prior',['paper/figure-data/'+name for name in names],'Cold-calibrated root switching and expected costs. Measured saving is the mean of paired input-level savings, with percentile intervals over 10,000 input bootstrap resamples.',seed='20261120 for paired input bootstrap')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-dir',type=Path,default=d.ROOT/'runs/active/fgcs-native-prior-20261120/prior')
    args=p.parse_args()
    export(args.run_dir);draw()
