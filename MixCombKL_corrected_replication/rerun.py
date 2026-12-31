"""Paired original-vs-corrected replication with paper setup, preserving legacy hyperparameters."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("OMP_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
os.environ.setdefault("MPLBACKEND","Agg")
import numpy as np, math, json, csv, time, argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import Mixcombkl_original as orig
import Mixcombkl_corrected as corr

D,M,T,NR,SEED=8,3,5000,20,3600
ALPHAS=[0.0,.25,.5,1.0]
S=orig.all_m_subsets(D,M)
N=len(S)
rho0=S.sum(0)/(M*N)
lambda_min=np.linalg.eigvalsh(S.T@S/N).min()
C=lambda_min/M**1.5
# Reproduce original code's rho_min choice in BOTH arms to isolate fixes.
gamma=math.sqrt(M*math.log(1/rho0.min()))/(math.sqrt(M*math.log(1/rho0.min()))+math.sqrt(C*(C*M*M*D+M)*T))
eta=gamma*C

def gap_mse(est,truth):
    err=est-truth
    i,j=np.triu_indices(len(err),1)
    return float(np.mean((err[i]-err[j])**2))

def trial(task):
    version,a,r=task
    mod=orig if version=="original" else corr
    mu=np.random.default_rng(SEED+9999).uniform(.1,.9,size=(NR,D))[r]
    seed=SEED+r
    env=mod.BernoulliMsetsEnv(mu,S,rng=seed+12345)
    regret,Rsuper,Rbase,logs=mod.mixcombkl(S,env,T=T,alpha=a,gamma=gamma,eta=eta,seed=seed)
    P=logs["plist"]
    U=logs["Utlist"]
    played=S[logs["Klist"]]
    Y=logs["Ylist"]
    true_super=S@mu
    pseudo=float(np.sum(np.max(true_super)-played@mu))
    # Reconstruct legacy plotted estimator exactly, for comparison only.
    pi_marg=P@S
    pi_marg[U]=S.mean(0)
    weights=played/np.maximum(pi_marg,1e-12)
    mu_iw=(weights*(Y[:,None]*M)).sum(0)/np.maximum(weights.sum(0),1e-12)
    # Batched 8x8 symmetric covariance eigenvalues, same tolerance as pseudoinverse.
    covs=np.einsum("tn,ni,nj->tij",P,S.astype(float),S.astype(float),optimize=True)
    eig=np.linalg.eigvalsh(covs)
    ranks=(eig>eig[:,-1,None]*1e-8).sum(1)
    return dict(version=version,alpha=a,run=r,seed=seed,realized_regret=float(regret[-1]),pseudo_regret=pseudo,
                mse_base=gap_mse(Rbase/T,mu),mse_super=gap_mse(Rsuper/T,true_super),
                mse_base_legacy=gap_mse(mu_iw,mu),mse_super_legacy=gap_mse(S@mu_iw,true_super),
                rank_min=int(ranks.min()),rank_deficient_fraction=float((ranks<D).mean()),
                lambda_floor=float(eig[:,0].min()),explore_count=int(U.sum()),
                regret_curve=regret.tolist())

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--workers",type=int,default=8)
    p.add_argument("--output",default="results")
    args=p.parse_args()
    out=Path(args.output);out.mkdir(exist_ok=True)
    tasks=[(v,a,r) for r in range(NR) for a in ALPHAS for v in ("original","corrected")]
    done={}
    f=out/"trials.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            z=json.loads(line);done[z["version"],z["alpha"],z["run"]]=z
    pending=[x for x in tasks if x not in done]
    print("Configuration",dict(d=D,m=M,T=T,n_runs=NR,seed_start=SEED,gamma=gamma,eta=eta),"pending",len(pending),flush=True)
    start=time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as pool, f.open("a") as fp:
        futures={pool.submit(trial,task):task for task in pending}
        for result in as_completed(futures):
            z=result.result()
            done[z["version"],z["alpha"],z["run"]]=z
            fp.write(json.dumps(z)+"\n");fp.flush()
            print(f"{len(done)}/{len(tasks)} {z['version']} alpha={z['alpha']} run={z['run']} R={z['realized_regret']:.1f} MSE_M={z['mse_super']:.5g} rankmin={z['rank_min']} [{time.time()-start:.1f}s]",flush=True)
    results=[done[t] for t in tasks]
    np.savez_compressed(out/"regret_curves.npz",**{f"{v}_alpha_{a}":np.array([done[v,a,r]["regret_curve"] for r in range(NR)]) for v in ("original","corrected") for a in ALPHAS})
    mcols=["realized_regret","pseudo_regret","mse_base","mse_super","mse_base_legacy","mse_super_legacy","rank_deficient_fraction","lambda_floor","explore_count"]
    trial_fields=[k for k in results[0] if k!="regret_curve"]
    with (out/"trials.csv").open("w") as fp:
        w=csv.DictWriter(fp,fieldnames=trial_fields);w.writeheader();w.writerows({k:z[k] for k in trial_fields} for z in results)
    summary=[]
    for v in ("original","corrected"):
        for a in ALPHAS:
            group=[done[v,a,r] for r in range(NR)]
            row={"version":v,"alpha":a}
            for k in mcols:
                arr=np.array([z[k] for z in group])
                row[k+"_mean"]=float(arr.mean()); row[k+"_sd"]=float(arr.std(ddof=1))
            summary.append(row)
    with (out/"summary.csv").open("w") as fp:
        w=csv.DictWriter(fp,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    print("SUMMARY",json.dumps(summary),flush=True)
if __name__=="__main__": main()
