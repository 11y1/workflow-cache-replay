"""Draw the manuscript figure from per-setting ratios and paired sequencing effects."""
import argparse
import csv
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


def read(path):
    with path.open(encoding="utf8",newline="") as stream:
        return list(csv.DictReader(stream,delimiter="\t"))


def plot(data, output):
    conv=read(data/"by-setting.tsv")
    seq=read(data/"sequencing-mix.tsv")
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"ps.fonttype":42,
                         "axes.labelcolor":"#242424","xtick.color":"#242424","ytick.color":"#242424"})
    fig=plt.figure(figsize=(7.05,4.36))
    gs=fig.add_gridspec(2,2,left=.165,right=.98,bottom=.102,top=.866,
                        height_ratios=[1.35,1],wspace=.16,hspace=.85)
    styles=[("fixed","o","#006d77",.18),("adaptive","^","#b24a12",0),
            ("reference_delivery","s","#333333",-.18)]
    fig.text(.015,.975,"a",weight="bold",fontsize=11,va="top")
    fig.text(.054,.975,"Convolution job time relative to native recomputation",weight="bold",fontsize=10,va="top")
    for col,context in enumerate(("cold","warm_inputs")):
        ax=fig.add_subplot(gs[0,col])
        group=[r for r in conv if r["context"]==context]
        for k,row in enumerate(group):
            y=5-k
            if int(row["fixed_reuses"]):
                ax.axhspan(y-.46,y+.46,color="#e9eeee",zorder=0,lw=0)
            for arm,mark,color,shift in styles:
                ax.plot(float(row[arm+"_to_native"]),y+shift,marker=mark,ms=4.7,
                        mfc="white" if arm=="reference_delivery" else color,mec=color,mew=.9,ls="none")
        ax.axvline(1,color="#525252",lw=.85,ls=(0,(3,2)),zorder=1)
        ax.set_xscale("log",base=2)
        ax.set_xlim(.048,4.55); ax.set_ylim(-.55,5.55)
        ax.set_xticks([.0625,.125,.25,.5,1,2,4],["1/16","1/8","1/4","1/2","1","2","4"])
        ax.tick_params(axis="x",length=2.5,pad=2); ax.tick_params(axis="y",length=0,pad=4)
        labels=[]
        for r in group:
            n,_,files=map(int,re.findall(r"\d+",r["profile"]))
            labels.append(f"{n:,} / {files}")
        ax.set_yticks(list(range(5,-1,-1)),labels if col==0 else [""]*6)
        ax.spines["left"].set_visible(False)
        ax.set_title(("Fresh context","Source bytes preloaded")[col],fontsize=8.5,pad=6)
    fig.text(.016,.888,"Samples / files",fontsize=7.1)
    keys=[Line2D([],[],marker=m,color=c,ms=4.6,lw=0,mfc="white" if arm=="reference_delivery" else c)
          for arm,m,c,_ in styles]
    keys.append(Patch(facecolor="#e9eeee",edgecolor="#a4b0b0",linewidth=.5))
    fig.legend(keys,["Economic fixed","Adaptive","Serve reference","Both certify FFT"],
               loc="center",bbox_to_anchor=(.54,.44),ncol=4,frameon=False,fontsize=7.6,
               handlelength=1.3,columnspacing=1.45,handletextpad=.4)
    fig.text(.015,.372,"b",weight="bold",fontsize=11,va="top")
    fig.text(.054,.372,"Projected saving per four-file sequencing request",weight="bold",fontsize=10,va="top")
    ax=fig.add_subplot(gs[1,:])
    ax.axhline(0,color="#555",lw=.75)
    for n,color,ls in [(0,"#006d77","-"),(5,"#434343","--")]:
        row=next(r for r in seq if r["method"]=="fixed" and int(r["deliveries_per_build"])==n)
        g,l,charge,p=[float(row[k]) for k in ("eligible_gain_s","omission_loss_s","charge_per_job_s","crossing")]
        ax.plot([0,1],[-l-charge,g-charge],color=color,lw=1.6,ls=ls,
                label="Reference available" if n==0 else "Build shared over 5 requests")
        ax.plot(p,0,marker="o",mfc="white",mec=color,ms=4,zorder=5)
        ax.annotate(f"{100*p:.0f}%",(p,0),xytext=(-6,4) if n==0 else (0,-13),
                    textcoords="offset points",ha="right" if n==0 else "center",color=color)
    ax.set_xlim(0,1); ax.set_ylim(-5.5,7.3)
    ax.set_yticks([-4,0,4]); ax.set_xticks([0,.25,.5,.75,1],["0","25","50","75","100"])
    ax.set_xlabel("Eligible candidates among cache hits (%)",labelpad=2)
    ax.set_ylabel("Seconds saved",labelpad=3)
    ax.tick_params(length=2.5,pad=2)
    ax.legend(frameon=False,loc="upper left",fontsize=7.6,borderaxespad=.1,handlelength=2.4)
    output.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(output,metadata={"Title":"Cost of checking eligible and ineligible workflow outputs",
                "Creator":"Matplotlib "+matplotlib.__version__,"CreationDate":None,"ModDate":None})
    plt.close(fig)
    print(json.dumps(dict(figure=output.name,width_in=7.05,height_in=4.36,matplotlib=matplotlib.__version__)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=Path(__file__).resolve().parent/"analysis")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    plot(args.data,args.out)
