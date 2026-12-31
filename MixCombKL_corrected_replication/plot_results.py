from pathlib import Path
import csv, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
out=Path("results")
rows=list(csv.DictReader((out/"summary.csv").open()))
index={(x["version"],float(x["alpha"])):x for x in rows}
A=[0,.25,.5,1]
def values(v,k):
    return np.array([float(index[v,a][k]) for a in A])
curves=np.load(out/"regret_curves.npz")
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
fig, ax=plt.subplots(2,2,figsize=(11.6,8.0),layout="constrained")
colors=plt.get_cmap("tab10").colors
for i,a in enumerate(A):
    for v,ls in [("original","--"),("corrected","-")]:
        x=curves[f"{v}_alpha_{float(a)}"]
        t=np.arange(1,x.shape[1]+1)
        ax[0,0].plot(t,x.mean(0),color=colors[i],ls=ls,lw=1.7,label=f"α={a:g}, {v}")
ax[0,0].set(title="A   Cumulative realized regret",xlabel="Round",ylabel="Mean cumulative regret")
ax[0,0].legend(ncol=2,fontsize=8,frameon=False)
for panel,key,title in [(ax[0,1],"mse_base","B   Base-arm gap MSE"),(ax[1,0],"mse_super","C   Super-arm gap MSE")]:
    x=np.arange(len(A)); width=.26
    for i,(v,k,label,c) in enumerate([("original",key+"_legacy","Original plotted IW","#a5a5a5"),("original",key,"Original accumulator","#df8f44"),("corrected",key,"Corrected accumulator","#3476aa")]):
        mean=values(v,k+"_mean")
        sd=values(v,k+"_sd")
        panel.bar(x+(i-1)*width,mean,width,label=label,color=c,yerr=sd/np.sqrt(20),capsize=2)
    panel.set_yscale("log")
    panel.set(title=title,xlabel="α",ylabel="Mean MSE (log scale)",xticks=x,xticklabels=[f"{a:g}" for a in A])
    panel.legend(fontsize=8,frameon=False)
# Show each run's minimum eigenvalue; zero or tiny negative roundoff shown at 1e-15.
trialrows=list(csv.DictReader((out/"trials.csv").open()))
x=np.arange(len(A))
for i,(v,c) in enumerate([("original","#df8f44"),("corrected","#3476aa")]):
    for j,a in enumerate(A):
        ys=np.array([float(z["lambda_floor"]) for z in trialrows if z["version"]==v and float(z["alpha"])==a])
        ax[1,1].scatter(np.full(len(ys),j+(i-.5)*.24),np.maximum(1e-15,ys),color=c,s=15,alpha=.6,label=v if j==0 else None)
        ax[1,1].plot([j+(i-.5)*.24-.07,j+(i-.5)*.24+.07],[max(1e-15,np.median(ys))]*2,color=c,lw=2)
ax[1,1].axhline(.05665002939810454*3*(8-3)/(8*7),ls=":",color="#3476aa",label="γ λ_min(Σ_u)")
ax[1,1].set(title="D   Smallest covariance eigenvalue in each run",xlabel="α",ylabel="Minimum across 5,000 rounds (log)",xticks=x,xticklabels=[f"{a:g}" for a in A],yscale="log")
ax[1,1].legend(frameon=False,fontsize=8)
fig.suptitle("MixCombKL — paired replication of AISTATS Experiment 7\n8 base arms · 3 per action · 5,000 rounds · 20 seeds per α",fontsize=15)
fig.savefig(out/"mixcombkl_comparison.png",dpi=180)
fig.savefig(out/"mixcombkl_comparison.pdf")
