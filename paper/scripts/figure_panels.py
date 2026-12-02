"""Journal-size figures: data and uncertainty are preserved; encodings are explicit."""
import numpy as np
import statistics as st
from itertools import product
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, FixedLocator, NullFormatter
import figure_data as d

BLUE = '#2166A1'
TEAL = '#087E83'
RUST = '#B85C2B'
INK = '#242C34'
GRAY = '#66717C'
PURPLE = '#7B5C86'
LIGHT = '#E8EDF1'
COLORS = {'CAV-Plan': BLUE, 'static': RUST, 'static_select': TEAL,
          'EC2': PURPLE, 'full_audit': PURPLE, 'always_rerun': INK}
MARKERS = {'CAV-Plan': 'o', 'static': 's', 'static_select': '^',
           'EC2': 'D', 'full_audit': '^', 'always_rerun': 'x'}
STYLES = {'CAV-Plan': '-', 'static': (0, (5, 2)), 'static_select': (0, (2, 1)), 'EC2': '-.'}
IDS = ['DRR018436', 'DRR018440', 'DRR021772', 'DRR021784', 'DRR031243', 'DRR031246']
# Typography at the manuscript's final figure width, in points.
FONT_FAMILY = 'DejaVu Sans'
SMALL_FONT = 8
LABEL_FONT = 9
TITLE_FONT = 9.5
PANEL_FONT = 10.5


def axis(ax, grid='y'):
    for side in ['left', 'bottom', 'top', 'right']:
        ax.spines[side].set_visible(True)
        ax.spines[side].set_color('#59636D')
        ax.spines[side].set_linewidth(.65)
    ax.tick_params(axis='both', which='both', direction='in', top=False, right=False,
                   bottom=True, left=True, labeltop=False, labelright=False,
                   length=3, width=.65, color='#59636D', pad=4)
    ax.tick_params(which='minor', length=1.7, width=.5)
    if grid: ax.grid(axis=grid, color='#E3E8ED', linewidth=.55)
    ax.set_axisbelow(True)


def panel(ax, letter, title, y=1.055):
    ax.text(0, y, letter, transform=ax.transAxes, weight='bold', fontsize=PANEL_FONT,
            va='bottom', ha='left', color=INK)
    ax.annotate(title, (0,y), xycoords='axes fraction', xytext=(14,0),
                textcoords='offset points', fontsize=TITLE_FONT, va='bottom', ha='left', color=INK)


def method_handles(methods):
    return [Line2D([], [], color=COLORS[m], marker=MARKERS[m], lw=1.2,
                   ls=STYLES.get(m, 'none'), ms=4.6 if m=='static' else 4.0,
                   mfc=COLORS[m] if m == 'CAV-Plan' else 'white',
                   label=d.LABELS[m]) for m in methods]


def save(fig, name, sources, transformation):
    d.save(fig, name, sources, transformation)


def protocol():
    from protocol_figure import build_protocol
    return build_protocol(d.FIG)


def budget():
    values = d.budget_data()
    methods = ['CAV-Plan', 'static', 'static_select', 'EC2']
    fig = plt.figure(figsize=(d.WIDTH, 3.65))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.35, 1], left=.095, right=.985,
                          bottom=.15, top=.78, hspace=.12, wspace=.22)
    differences = []
    for j, kind in enumerate(['unit', 'cost']):
        upper = fig.add_subplot(gs[0, j]); lower = fig.add_subplot(gs[1, j], sharex=upper)
        baseline = np.array([float(r['coverage']) for r in values if r['metric']==kind and r['method']=='static'])
        for m in ['EC2', 'static_select', 'static', 'CAV-Plan']:
            v = [r for r in values if r['metric']==kind and r['method']==m]
            x = np.array([float(r['x']) for r in v]); y = np.array([float(r['coverage']) for r in v])
            upper.plot(x, y, color=COLORS[m], ls=STYLES[m], marker=MARKERS[m],
                       mfc=COLORS[m] if m=='CAV-Plan' else 'white', ms=5.3 if m=='static' else 3.8,
                       lw=1.45 if m=='CAV-Plan' else 1.1, zorder=5 if m=='CAV-Plan' else 4)
            if m!='static':
                delta=100*(y-baseline)
                lower.plot(x, delta, color=COLORS[m], ls=STYLES[m], marker=MARKERS[m],
                           mfc=COLORS[m] if m=='CAV-Plan' else 'white', ms=3.5, lw=1.1)
                differences.extend(dict(metric=kind,method=m,x=float(a),difference_pp=float(b)) for a,b in zip(x,delta))
        upper.set(ylim=(0, 1), yticks=[0,.25,.5,.75,1]); upper.tick_params(labelbottom=False)
        upper.yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=''))
        lower.set_ylim(-13, 13); lower.set_yticks([-10,0,10]); lower.axhline(0,color=GRAY,lw=.8)
        lower.set_xticks(range(9) if kind=='unit' else [0,.25,.5,.75,1])
        if kind=='cost':lower.xaxis.set_minor_locator(FixedLocator(np.arange(9)/8))
        lower.set_xlabel('Additional actions' if kind=='unit' else 'Fraction of frozen action cost')
        if j==0:
            upper.set_ylabel('Determinate coverage (%)'); lower.set_ylabel('Δ coverage\n(pp)')
            paired=d.tsv(d.PAPER/'supplementary-data/core-three-action-pairs.tsv')
            assert sum(int(r['episodes']) for r in paired)==3072
            assert all(r['cav_decision']==r['budget_specific_static_decision'] for r in paired)
            at_three=float(next(r['coverage'] for r in values if r['metric']=='unit'
                                and r['method']=='CAV-Plan' and int(r['budget_index'])==3))
        paired_grid=d.tsv(d.PAPER/'figure-data/core-budget-specific-curves.tsv')
        assert all(abs(float(r['fixed_coverage'])-float(r['cav_coverage']))<1e-12
                   for r in paired_grid if r['metric']==kind)
        panel(upper,chr(97+j),'Action budget' if kind=='unit' else 'Cost budget')
        axis(upper); axis(lower)
    handles = method_handles(methods)
    handles[1].set_label('Model static (nine-point AUC)')
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51,.995),
               ncol=4,frameon=False,handlelength=2.1,columnspacing=1.25)
    fig.text(.54,.905,'Budget-specific static overlaps CAV-Plan at all 18 points',
             ha='center',va='center',fontsize=SMALL_FONT,color=GRAY)
    # Keep the numerical export in its original method order.
    differences.sort(key=lambda r: (['unit','cost'].index(r['metric']),
                                   ['CAV-Plan','static_select','EC2'].index(r['method']),r['x']))
    d.table('fig02-budget-differences.tsv',differences)
    save(fig,'fig03-budget',['paper/figure-data/fig02-budget-curves.tsv',
         'runs/active/fgcs-submission-core-20261024/main-comparison.json',
         'paper/supplementary-data/core-three-action-pairs.tsv',
         'paper/figure-data/core-budget-specific-curves.tsv'],
         'Upper: within-entity then H01-H03 equal-source coverage, displayed as percent. Model static selects for AUC over all nine points. Budget-specific static matches CAV-Plan at every point (all 55296 paired decisions), so its coincident curve is annotated. Lower: differences from nine-point model static in percentage points. No smoothing or coordinate jitter.')


def sapporo():
    data=d.tsv(d.CORE/'sapporo-input-timings.tsv'); d.table('fig03-input-means.tsv',data)
    pairs={r['accession']:int(r['pairs']) for r in data}
    methods=['CAV-Plan','static','full_audit','always_rerun']
    fig,axs=plt.subplots(2,2,figsize=(d.WIDTH,3.85),sharex=True,sharey=True)
    for i,variant in enumerate(['clean','bad_binding']):
        for j,cache in enumerate(['cold','warm_inputs']):
            ax=axs[i,j]
            for k,m in enumerate(methods):
                xs=[float(next(r['mean_s'] for r in data if r['accession']==s and r['cache']==cache and r['variant']==variant and r['method']==m)) for s in IDS]
                marker_kw = {'color':COLORS[m]} if m=='always_rerun' else {
                    'facecolors':COLORS[m] if m=='CAV-Plan' else 'white','edgecolors':COLORS[m]}
                ax.scatter(xs,np.arange(6)+(k-1.5)*.23,s=17 if m=='CAV-Plan' else 15,
                           marker=MARKERS[m],linewidths=.9,zorder=4,**marker_kw)
            for k in range(6):
                if k%2==0:ax.axhspan(k-.49,k+.49,color='#F4F7FA',zorder=0)
                ax.axhline(k+.5,color=LIGHT,lw=.45,zorder=1)
            ax.set_yticks(range(6),[s[3:]+'  '+str(pairs[s]//1000)+'k' for s in IDS])
            ax.set(ylim=(5.6,-.6),xlim=(0,27),xticks=[0,5,10,15,20,25])
            panel(ax,chr(97+i*2+j),('Valid' if i==0 else 'Binding violation')+' · '+('cold' if j==0 else 'preloaded'))
            axis(ax,grid=None)
            if i==1:ax.set_xlabel('Complete job time (s)')
    fig.text(.015,.875,'Input: DRR suffix\nand read pairs',fontsize=8,color=GRAY,ha='left',va='bottom')
    handles=method_handles(methods)
    for h in handles:h.set_linestyle('none')
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.57,1),ncol=4,
               frameon=False,columnspacing=1.4,handletextpad=.5)
    fig.subplots_adjust(left=.175,right=.985,bottom=.13,top=.82,hspace=.42,wspace=.17)
    save(fig,'fig04-complete-time',['runs/active/fgcs-submission-core-20261024/sapporo-input-timings.tsv'],
         'Horizontal observations identify the same six BioSamples in all panels. Each mean uses three repetitions. Vertical method offsets are deterministic; seconds scales are identical and start at zero. Every one of 96 means remains visible.')
    ratios(data)


def ratios(data):
    report=d.read(d.CORE/'sapporo-comparison.json');out=[]
    fig=plt.figure(figsize=(d.WIDTH,4.35))
    ax=fig.add_axes([.36,.21,.345,.68])
    yy=[]; row=0; tests=[]
    for vi,variant in enumerate(['clean','bad_binding']):
        if vi:row+=.8
        group_top=row
        for other in ['always_rerun','static','full_audit']:
            for cache in ['cold','warm_inputs']:
                rv=[]
                for s in IDS:
                    def get(m):return float(next(r['mean_s'] for r in data if r['accession']==s and r['cache']==cache and r['variant']==variant and r['method']==m))
                    ratio=get('CAV-Plan')/get(other);rv.append(ratio)
                    out.append(dict(accession=s,variant=variant,cache=cache,comparator=other,ratio=ratio))
                r=next(r for r in report['contrasts'] if r['cache']==cache and r['variant']==variant and r['contrast']=='CAV-Plan / '+other)['paired_mean_ratio']
                mean=r['mean'];lo,hi=r['ci95'];assert abs(mean-st.mean(rv))<1e-10
                logs=np.log(rv)
                observed=abs(float(np.mean(logs)))
                pvalue=sum(abs(float(np.mean(logs*np.array(signs))))>=observed-1e-14
                           for signs in product((-1,1),repeat=len(rv)))/2**len(rv)
                tests.append(dict(variant=variant,comparator=other,cache=cache,p=pvalue,n=len(rv)))
                ax.scatter(rv,row+np.linspace(-.15,.15,6),s=10,facecolors='none',edgecolors='#A1A9B0',linewidths=.65,zorder=2)
                ax.plot([lo,hi],[row,row],color=BLUE,lw=1.8,zorder=4)
                ax.scatter([mean],[row],s=25,marker='D',facecolors=BLUE if cache=='cold' else 'white',edgecolors=BLUE,lw=1,zorder=5)
                yy.append((row,variant,other,cache,mean,lo,hi));row+=1
        if vi==0: ax.axhline(row-.55,color='#BFC8D0',lw=.7,xmin=-.87,xmax=1.67,clip_on=False)
    for start in [0,4,6.8,10.8]:ax.axhspan(start-.45,start+1.45,color='#F6F8FA',zorder=0)
    ax.set(xlim=(0,1.5),ylim=(row-.3,-.9),yticks=[],xticks=[0,.5,1,1.5],xlabel='Time ratio: CAV-Plan / comparator')
    ax.axvline(1,color=INK,lw=.9,ls=(0,(3,3)));axis(ax,grid='x')
    running=0.
    for rank,index in enumerate(sorted(range(len(tests)),key=lambda i:tests[i]['p'])):
        running=max(running,min(1.,(len(tests)-rank)*tests[index]['p']))
        tests[index]['holm_p']=running
    for (y,variant,other,cache,mean,lo,hi),test in zip(yy,tests):
        # Figure-level aligned columns stay independent of plot's numerical x scale.
        py=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
        if cache=='cold':fig.text(.025,py,d.LABELS[other],fontsize=SMALL_FONT,va='center')
        fig.text(.255,py,'Cold' if cache=='cold' else 'Preloaded',fontsize=SMALL_FONT,va='center',color=GRAY)
        fig.text(.73,py,f'{mean:.3f} [{lo:.3f}, {hi:.3f}]',fontsize=SMALL_FONT,va='center')
    fig.text(.025,.95,'COMPARATOR',fontsize=8,weight='bold',color=GRAY)
    fig.text(.255,.95,'CONTEXT',fontsize=8,weight='bold',color=GRAY)
    fig.text(.73,.95,'MEAN [95% CI]',fontsize=8,weight='bold',color=GRAY)
    fig.legend(handles=[
        Line2D([],[],marker='o',mfc='white',mec='#77828D',ls='none',label='BioSample ratio',ms=3.6),
        Line2D([],[],marker='D',color=BLUE,ls='none',label='Input-equal mean',ms=4.3),
        Line2D([],[],color=BLUE,lw=1.5,label='95% bootstrap CI')],
        loc='lower center',bbox_to_anchor=(.52,.047),ncol=3,frameon=False,
        handlelength=1.3,columnspacing=1.6)
    fig.text(.52,.019,'All Holm-adjusted paired sign-flip p ≥ 0.05 (12 contrasts)',
             fontsize=SMALL_FONT,color=GRAY,ha='center')
    for y,title in [(-.65,'Valid candidate'),(6.15,'Binding violation')]:
        py=fig.transFigure.inverted().transform(ax.transData.transform((0,y)))[1]
        fig.text(.025,py,title,fontsize=9,weight='bold',color=INK)
    d.table('fig04-paired-ratios.tsv',out)
    d.table('fig04-paired-tests.tsv',tests)
    save(fig,'fig05-ratios',['paper/figure-data/fig04-paired-ratios.tsv',
         'runs/active/fgcs-submission-core-20261024/sapporo-comparison.json'],
         'All 12 paired contrasts. Six open input points per row; diamond=equal-input mean; line=percentile 95% input bootstrap CI,10000 resamples,seed20261030. Filled/hollow diamonds distinguish cold/preloaded; estimates also printed. Post hoc exact paired sign-flip tests use six log input ratios and Holm adjustment across 12 contrasts. Numerical coordinates unchanged.')


def mechanisms():
    report=d.read(d.OLD/'report/summary.json');timing=d.tsv(d.OLD/'report/timing-decomposition.tsv')
    d.table('fig05-components.tsv',timing)
    fig=plt.figure(figsize=(d.WIDTH,3.95))
    ax=fig.add_axes([.14,.72,.82,.18])
    groups=[('Acquisition', ['access_s','parse_s','hash_s','compute_s'],GRAY),
            ('Certificate replay',['certificate_s'],BLUE),
            ('Consumption',['consume_s'],TEAL),('Planning + residual',[], '#D5DBE1')]
    grouped=[];left=np.zeros(2)
    for label,fields,color in groups:
        vals=[]
        for cache in ['cold','warm_inputs']:
            r=next(r for r in timing if r['family']=='sapporo' and r['cache']==cache)
            total=float(r['total_s'])
            value=sum(float(r[f]) for f in fields) if fields else total-sum(float(r[f]) for _,fs,_ in groups[:3] for f in fs)
            vals.append(100*value/total);grouped.append(dict(cache=cache,component=label,seconds=value,share=100*value/total))
        ax.barh([1,0],vals,left=left,height=.54,color=color,edgecolor='white',lw=.8,label=label,
                hatch='///' if label=='Consumption' else '..' if label=='Planning + residual' else '')
        if label in ['Acquisition','Certificate replay']:
            for i,y in enumerate([1,0]):ax.text(left[i]+vals[i]/2,y,
                ('Acquisition ' if label=='Acquisition' else 'Replay ')+f'{vals[i]:.1f}%',
                ha='center',va='center',color='white',fontsize=SMALL_FONT)
        left+=vals
    ax.set(yticks=[1,0],yticklabels=['Cold','Preloaded'],xlim=(0,100),xticks=[0,25,50,75,100])
    axis(ax,grid=None)
    panel(ax,'a','Share of fixed-audit reuse time (%)',y=1.22)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.34),ncol=4,frameon=False,fontsize=8,
              handlelength=1.1,columnspacing=1.2)
    d.table('fig05-component-groups.tsv',grouped)
    axb=fig.add_axes([.12,.14,.33,.35]);axc=fig.add_axes([.64,.14,.335,.35])
    ab=d.read(d.OLD/'runtime-ablation.json')['rows'];out=[]
    for j,cache in enumerate(['cold','warm_inputs']):
        sub=[r for r in ab if r['family']=='sapporo' and r['cache']==cache]
        rr=[r['optimized']['wall_s']/r['baseline']['wall_s'] for r in sub]
        for r,ratio in zip(sub,rr):out.append(dict(family='sapporo',cache=cache,repeat=r['repeat'],ratio=ratio,baseline_s=r['baseline']['wall_s'],optimized_s=r['optimized']['wall_s']))
        axb.scatter(rr,j+np.linspace(-.14,.14,len(rr)),color=BLUE,s=19,facecolors='white',linewidths=.85,zorder=3)
        axb.scatter([st.median(rr)],[j],marker='|',s=180,lw=2,color=INK,zorder=4)
        axb.text(st.median(rr),j-.28,f'median {st.median(rr):.3f}',ha='center',fontsize=8,color=INK)
    axb.set_xscale('log')
    axb.axvline(1,color=GRAY,lw=.8,ls='--');axb.set(yticks=[0,1],yticklabels=['Cold (9)','Preloaded (9)'],ylim=(1.55,-.55),
             xlim=(.18,3.6),xticks=[.25,.5,1,2,3],xticklabels=['0.25','0.5','1','2','3'],
             xlabel='Optimized / original time (log scale)')
    axb.xaxis.set_minor_formatter(NullFormatter())
    axis(axb,grid='x')
    panel(axb,'b','Executor ablation')
    cert=report['diagnostics']['certificate_error'];d.table('fig05-certificate-mae.tsv',cert)
    for j,family in enumerate(['galaxy','sapporo','lowpass']):
        r=next(r for r in cert if r['family']==family);a=1000*r['old_mae_s'];b=1000*r['new_mae_s']
        axc.plot([b,a],[j,j],color='#B6C0C9',lw=2,zorder=1)
        axc.scatter([a],[j],marker='s',s=23,facecolors='white',edgecolors=GRAY,zorder=3)
        axc.scatter([b],[j],marker='o',s=25,facecolors=BLUE,edgecolors=BLUE,zorder=3)
        axc.annotate(f'{a:.2f}',(a,j),xytext=(3,10) if a<10 else (-2,10),
                     textcoords='offset points',ha='left' if a<10 else 'right',fontsize=8,color=GRAY)
        axc.annotate(f'{b:.2f}',(b,j),xytext=(3,-11),textcoords='offset points',
                     ha='left',fontsize=8,color=BLUE)
    axc.set(yticks=range(3),yticklabels=['Galaxy (1)','Sapporo (1)','Lowpass (12)'],ylim=(2.65,-.65),xlim=(-2,82),
            xticks=[0,20,40,60,80],xlabel='Certificate-time MAE (ms)')
    axis(axc,grid='x')
    panel(axc,'c','Replay-time prediction')
    axc.legend(handles=[Line2D([],[],marker='s',mfc='white',color=GRAY,ls='none',label='Constant'),
                        Line2D([],[],marker='o',color=BLUE,ls='none',label='Evidence set')],
               loc='lower right',bbox_to_anchor=(1,-.02),frameon=False,fontsize=8,handletextpad=.3)
    d.table('fig05-ablation.tsv',out)
    save(fig,'fig06-mechanisms',['runs/active/fgcs-paper-ready-20261024/report/timing-decomposition.tsv',
         'runs/active/fgcs-paper-ready-20261024/runtime-ablation.json','runs/active/fgcs-paper-ready-20261024/report/summary.json'],
         'Panel a: original single-input Sapporo fixed-audit; acquisition sums access,parse,hash,scientific/action work; read is within access; final group=planning+unattributed residual. Panel b: all nine paired technical ratios/cache on a log axis, median mark. Panel c: input-equal MAE (n in labels); both endpoints printed. Values unchanged.')


def economics():
    layout=d.tsv(d.PAPER/'supplementary-data/layout-costs.tsv')
    boundary=d.read(d.ROOT/'runs/active/fgcs-decision-boundary-20261117/boundary-curves.json')['rows']
    fig=plt.figure(figsize=(d.WIDTH,3.15))
    ax=fig.add_axes([.085,.23,.31,.61]);axes=[fig.add_axes([.53,.31,.19,.48]),fig.add_axes([.785,.31,.19,.48])]
    for n,color in [(512,BLUE),(2048,TEAL)]:
        for cache,ls,marker in [('cold','-','o'),('warm_inputs','--','s')]:
            marker={(512,'cold'):'o',(512,'warm_inputs'):'^',(2048,'cold'):'s',(2048,'warm_inputs'):'D'}[n,cache]
            vals=[float(next(r['verification_to_rerun'] for r in layout if r['profile_cache']==f'lowpass/n{n}-f{f}/{cache}')) for f in [1,8,32]]
            ax.plot([1,8,32],vals,color=color,ls=ls,marker=marker,ms=4.4,mfc=color if cache=='cold' else 'white',lw=1.3,
                    label=f'{n} samples · '+('cold' if cache=='cold' else 'preloaded'))
    ax.set_xscale('log',base=2)
    ax.axhline(1,color=GRAY,lw=.8,ls=':');ax.text(32,1.22,'native parity',ha='right',fontsize=8,color=GRAY)
    ax.set(xticks=[1,8,32],xticklabels=['1','8','32'],xlim=(.8,40),
           xlabel='Input shards (log scale)',ylabel='Verify + consume / native cost',ylim=(0,10.3))
    ax.xaxis.set_minor_locator(FixedLocator([2,4,16]));ax.xaxis.set_minor_formatter(NullFormatter())
    axis(ax);panel(ax,'a','Lowpass layouts',y=1.14)
    ax.legend(frameon=False,loc='upper left',fontsize=8,handlelength=1.7,labelspacing=.35)
    for ax,profile,letter,title,setting in zip(axes,['sapporo','lowpass/n32768-w4096-f1'],['b','c'],
                                              ['Sapporo','Lowpass'],['Cold · read prefixes','Cold · 32,768 samples\n4,096 window · 1 file']):
        for method in ('static','CAV-Plan'):
            points=sorted((r for r in boundary if r['profile']==profile and r['method']==method),key=lambda r:r['replay_factor'])
            assert len(points)==3 and all(r['crossed'] for r in points)
            ax.plot([r['threshold'] for r in points],[r['replay_factor'] for r in points],
                    color=COLORS[method],marker=MARKERS[method],ls=STYLES[method],lw=1.3,
                    ms=6.0 if method=='static' else 3.6,mfc='white' if method=='static' else BLUE)
        ax.set_xscale('log',base=2)
        ax.set(xlim=(1/16,16),ylim=(.25,2.25),xticks=[1/16,1/4,1,4,16],
               xticklabels=['1/16','1/4','1','4','16'],yticks=[.5,1,2],yticklabels=['0.5','1','2'])
        ax.xaxis.set_minor_locator(FixedLocator([1/8,1/2,2,8]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        axis(ax)
        panel(ax,letter,title,y=1.28)
        ax.text(0,1.04,setting,transform=ax.transAxes,fontsize=8,ha='left',va='bottom',color=GRAY)
        ax.set_xlabel('Native cost multiplier\n(log scale)',fontsize=LABEL_FONT)
    axes[0].set_ylabel('Replay cost multiplier',fontsize=LABEL_FONT)
    handles=[Line2D([],[],color=BLUE,marker='o',ls='-',lw=1.3,ms=3.6,label='CAV-Plan'),
             Line2D([],[],color=RUST,marker='s',ls='--',lw=1.3,ms=6,mfc='white',label='Economic fixed')]
    fig.text(.75,.105,'Left of boundary: rerun; right: check',ha='center',fontsize=8,color=GRAY)
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.75,.005),ncol=2,
               frameon=False,fontsize=8,handlelength=1.8,columnspacing=1.4)
    d.table('fig06-decision-boundaries.tsv',boundary)
    save(fig,'fig07-economics',['runs/active/fgcs-paper-ready-20261024/report/layout-costs.tsv',
         'runs/active/fgcs-decision-boundary-20261117/freeze.json',
         'runs/active/fgcs-decision-boundary-20261117/boundary-curves.json'],
         'Panel a: original calibrated (checks+certificate+consumption)/native; shard count on log2 axis. Panels b,c: cold first-choice boundary, native estimate multiplier on log2 axis, independent replay multipliers 0.5/1/2 and unchanged check costs. Each point uses 12 logarithmic bisections within [1/16,16]; connecting lines guide the eye. Fixed orders are optimized at each query. Prior 0.5, modeled planning charge zero. Both policy series are plotted even when they overlap. No physical prices are varied.')


def journal_style():
    return {'font.family':FONT_FAMILY,'font.size':SMALL_FONT,'axes.labelsize':LABEL_FONT,
        'xtick.labelsize':SMALL_FONT,'ytick.labelsize':SMALL_FONT,'legend.fontsize':SMALL_FONT,
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,
        'axes.linewidth':.6,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','figure.facecolor':'white','mathtext.fontset':'dejavusans'}
def build_all():
    from prior_figure import draw as prior
    with plt.rc_context(journal_style()):
        protocol();budget();sapporo();mechanisms();economics()
        prior()
    print('Eight manuscript figures exported.',flush=True)
