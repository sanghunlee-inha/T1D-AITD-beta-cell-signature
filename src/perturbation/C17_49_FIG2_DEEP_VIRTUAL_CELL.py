#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
C17_49 | FIG.2 DEEP VIRTUAL BETA-CELL PERTURBATION ENGINE
=========================================================

This pipeline is designed to produce a genuine model-generated Fig.2 rather than
a re-plot of observed human donors.

Core analysis
-------------
1. Human-anchored 7-state manifold model, 5 independent seeds.
2. Validation-selected training length, followed by all-donor refit.
3. Sham-corrected single-axis dose x model-step perturbation.
4. Donor-level dose-trend inference + 10,000 bootstrap CI + BH-FDR.
5. Complete 15-pair interaction landscape with matched single-axis controls.
6. Control-origin state-space migration toward human Control/AAb/T1D centroids.
7. Dynamics sensitivity: damping alpha and sustained-vs-pulse forcing.
8. 5,000 matched-norm random-direction perturbation null.
9. 100,000 group-anchored virtual beta-cell baseline states via empirical
   Gaussian copula + Ledoit-Wolf covariance, followed by 6-axis Latin-hypercube
   perturbation.
10. Automatic Nature-style Main Fig.2 (a-f) + Supplementary Figs. S4-S8 in
    600-dpi PNG + vector PDF + SVG.

Important scientific limits
---------------------------
- The perturbation engine is a human-data-anchored conditional manifold model.
  It supports model-based mechanistic hypotheses, not biochemical causality.
- "Time" is reported as MODEL STEPS; no clinical-hour conversion is invented.
- "Dose" is expressed in pooled human-state SD units.
- All perturbation effects are compared with the same seed/donor/time SHAM.
- The 100k cohort represents virtual beta-cell STATE-SPACE samples, not real
  patients and not synthetic clinical records.
- No outcome or AUC is forced to pass. Sensitivity/QC failure is retained as HOLD.

Resume / safe stop
------------------
- Major stages have PASS markers and condition-level part files.
- Create STOP_C17_49.flag in the C17_49 output folder for a safe stop.
"""

from __future__ import annotations
import argparse, gc, hashlib, itertools, json, math, os, random, signal, sys, time, traceback, warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import qmc
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

warnings.filterwarnings("ignore")
STOP_REQUESTED=False

def handle_stop(signum,frame):
    global STOP_REQUESTED
    STOP_REQUESTED=True
    print("\nSAFE_STOP_REQUESTED=YES",flush=True)

signal.signal(signal.SIGINT,handle_stop)
if hasattr(signal,"SIGTERM"):
    signal.signal(signal.SIGTERM,handle_stop)

def now(): return time.strftime("%Y-%m-%d %H:%M:%S")
def mkdir(p): p=Path(p); p.mkdir(parents=True,exist_ok=True); return p

def atomic_json(obj,path):
    path=Path(path); mkdir(path.parent)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")
    os.replace(tmp,path)

def write_tsv(df,path):
    path=Path(path); mkdir(path.parent)
    tmp=path.with_suffix(path.suffix+".tmp")
    df.to_csv(tmp,sep="\t",index=False)
    os.replace(tmp,path)

def normalize_group(x):
    s=str(x).strip().upper().replace("-","_").replace(" ","_")
    if s in {"CONTROL","CTRL","ND","HEALTHY","NON_DIABETIC","NONDIABETIC"}: return "CONTROL"
    if s in {"AAB","AAB+","AAB_POS","AAB_POSITIVE","AUTOANTIBODY_POSITIVE"}: return "AAB"
    if s in {"T1D","TYPE1_DIABETES","TYPE_1_DIABETES","TYPE1DIABETES","LONG_T1D","LONGT1D"}: return "T1D"
    return s

def bh_fdr(p):
    p=np.asarray(p,float)
    q=np.full(len(p),np.nan)
    ok=np.isfinite(p)
    pv=p[ok]
    if len(pv)==0: return q
    order=np.argsort(pv)
    rank=pv[order]
    adj=rank*len(rank)/np.arange(1,len(rank)+1)
    adj=np.minimum.accumulate(adj[::-1])[::-1]
    adj=np.minimum(adj,1.0)
    back=np.empty_like(adj); back[order]=adj
    q[np.flatnonzero(ok)]=back
    return q

def pooled_sd(X):
    s=np.nanstd(np.asarray(X,float),axis=0,ddof=1)
    return np.where((~np.isfinite(s))|(s<1e-8),1.0,s)

def binary_y(groups):
    g=np.asarray([normalize_group(x) for x in groups],object)
    y=np.full(len(g),-1,int); y[g=="CONTROL"]=0; y[g=="T1D"]=1
    return y

def bootstrap_mean_ci(v,reps,seed):
    v=np.asarray(v,float); v=v[np.isfinite(v)]
    if len(v)<2: return np.nan,np.nan,np.nan
    rng=np.random.default_rng(seed)
    means=np.empty(reps,float)
    block=1000
    for a in range(0,reps,block):
        b=min(reps,a+block)
        ii=rng.integers(0,len(v),size=(b-a,len(v)))
        means[a:b]=v[ii].mean(axis=1)
    return float(v.mean()),float(np.quantile(means,.025)),float(np.quantile(means,.975))

def wilcoxon_zero(v):
    v=np.asarray(v,float); v=v[np.isfinite(v)]
    if len(v)<5 or np.allclose(v,0): return np.nan
    try: return float(stats.wilcoxon(v,zero_method="wilcox",alternative="two-sided",method="auto").pvalue)
    except: return np.nan

def check_stop(out):
    global STOP_REQUESTED
    if (Path(out)/"STOP_C17_49.flag").exists(): STOP_REQUESTED=True
    return STOP_REQUESTED

def gpu_info():
    try:
        import torch
        if torch.cuda.is_available():
            p=torch.cuda.get_device_properties(0)
            return {"cuda":True,"gpu":p.name,"vram_gb":round(p.total_memory/1024**3,1)}
        return {"cuda":False}
    except Exception as e:
        return {"cuda":False,"error":str(e)}

def file_sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

# -------------------------------------------------
# Human locked-state input
# -------------------------------------------------
def find_state_file(root):
    hits=list(Path(root).rglob("HUMAN_DONOR_LOCKED_STATE.tsv"))
    if not hits:
        raise FileNotFoundError("HUMAN_DONOR_LOCKED_STATE.tsv not found under completed C17_48_21 results.")
    return hits[0]

def resolve_meta(df):
    donor=next((c for c in ["donor_id","DONOR_ID_RESOLVED","donor","subject_id"] if c in df.columns),None)
    group=next((c for c in ["group","DISEASE_GROUP_RESOLVED","condition","phenotype"] if c in df.columns),None)
    source=next((c for c in ["source","dataset","cohort","study"] if c in df.columns),None)
    if donor is None or group is None: raise RuntimeError("Cannot resolve donor/group metadata.")
    return donor,group,source

def load_input(result,cfg):
    f=find_state_file(result)
    d=pd.read_csv(f,sep="\t",low_memory=False)
    donor,group,source=resolve_meta(d)
    states=cfg["states"]
    missing=[s for s in states if s not in d.columns]
    if missing: raise RuntimeError(f"Locked state columns missing: {missing}")
    cols=[donor,group]+([source] if source else [])+states
    m=d[cols].copy()
    m[group]=m[group].map(normalize_group)
    m=m[m[group].isin(["CONTROL","AAB","T1D"])].reset_index(drop=True)
    if m[donor].duplicated().any(): raise RuntimeError("Duplicate donor IDs in locked-state input.")
    X=m[states].apply(pd.to_numeric,errors="coerce")
    if X.isna().any().any():
        bad=X.isna().sum(); raise RuntimeError(f"Missing/non-numeric state values: {bad[bad>0].to_dict()}")
    return m,X.to_numpy(float),donor,group,source,f

# -------------------------------------------------
# Denoising state-manifold model
# -------------------------------------------------
def torch_setup(seed):
    import torch
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        try: torch.set_float32_matmul_precision("high")
        except: pass
        device=torch.device("cuda:0")
    else: device=torch.device("cpu")
    return torch,device

def build_net(p,hidden,latent):
    import torch.nn as nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc=nn.Sequential(nn.Linear(p,hidden),nn.GELU(),nn.LayerNorm(hidden),
                                   nn.Linear(hidden,latent),nn.GELU())
            self.dec=nn.Sequential(nn.Linear(latent,hidden),nn.GELU(),nn.Linear(hidden,p))
            self.cls=nn.Linear(latent,1)
        def forward(self,x):
            z=self.enc(x)
            return self.dec(z),self.cls(z).squeeze(-1)
    return Net()

def validation_metric(model,xv,Xv):
    import torch
    model.eval()
    with torch.no_grad():
        rec,_=model(xv)
    R=rec.detach().cpu().numpy()
    rhos=[]
    for j in range(Xv.shape[1]):
        r=stats.spearmanr(Xv[:,j],R[:,j]).statistic
        if np.isfinite(r): rhos.append(r)
    rho=float(np.mean(rhos)) if rhos else -1
    rmse=float(np.sqrt(np.mean((R-Xv)**2)))
    return rho-.10*rmse,rho,rmse

def select_epochs(X,groups,seed,cfg):
    import torch
    import torch.nn as nn
    mc=cfg["model"]
    g=np.asarray([normalize_group(x) for x in groups],object)
    strat=np.asarray([{"CONTROL":0,"AAB":1,"T1D":2}[x] for x in g],int)
    ntest=max(12,int(round(.20*len(X))))
    ss=StratifiedShuffleSplit(n_splits=1,test_size=ntest,random_state=seed)
    tr,va=next(ss.split(np.zeros(len(X)),strat))
    mu=X[tr].mean(0); sd=X[tr].std(0); sd=np.where(sd<1e-8,1,sd)
    Xt=(X[tr]-mu)/sd; Xv=(X[va]-mu)/sd
    torch,device=torch_setup(seed)
    model=build_net(X.shape[1],mc["hidden"],mc["latent"]).to(device)
    xt=torch.tensor(Xt,dtype=torch.float32,device=device)
    xv=torch.tensor(Xv,dtype=torch.float32,device=device)
    y=binary_y(g[tr])
    yt=torch.tensor(np.where(y<0,0,y),dtype=torch.float32,device=device)
    cm=torch.tensor(y>=0,dtype=torch.bool,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=mc["learning_rate"],weight_decay=mc["weight_decay"])
    mse=nn.MSELoss(); bce=nn.BCEWithLogitsLoss()
    best=-1e9; best_ep=1; wait=0; hist=[]
    for ep in range(1,mc["max_epochs"]+1):
        model.train()
        noise=torch.randn_like(xt)*mc["noise_sd"]
        mask=(torch.rand_like(xt)<mc["mask_fraction"]).float()
        xin=xt*(1-mask)+noise
        rec,logit=model(xin)
        loss=mse(rec,xt)
        if cm.any(): loss=loss+mc["classifier_weight"]*bce(logit[cm],yt[cm])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        score,rho,rmse=validation_metric(model,xv,Xv)
        hist.append((ep,float(loss.detach().cpu()),score,rho,rmse))
        if score>best+1e-5:
            best=score; best_ep=ep; wait=0
        else: wait+=1
        if ep==1 or ep%25==0:
            print(f"[MODEL_SELECT] seed={seed} epoch={ep} val_rho={rho:.3f} val_rmse={rmse:.3f} best={best_ep}",flush=True)
        if wait>=mc["patience"] and ep>=100: break
    return int(best_ep),pd.DataFrame(hist,columns=["epoch","loss","selection_score","val_mean_state_rho","val_rmse"])

def refit_all(X,groups,states,seed,epochs,cfg,model_dir):
    import torch
    import torch.nn as nn
    mc=cfg["model"]
    mu=X.mean(0); sd=X.std(0); sd=np.where(sd<1e-8,1,sd)
    Z=(X-mu)/sd
    torch,device=torch_setup(seed+9999)
    model=build_net(X.shape[1],mc["hidden"],mc["latent"]).to(device)
    z=torch.tensor(Z,dtype=torch.float32,device=device)
    y=binary_y(groups)
    yt=torch.tensor(np.where(y<0,0,y),dtype=torch.float32,device=device)
    cm=torch.tensor(y>=0,dtype=torch.bool,device=device)
    opt=torch.optim.AdamW(model.parameters(),lr=mc["learning_rate"],weight_decay=mc["weight_decay"])
    mse=nn.MSELoss(); bce=nn.BCEWithLogitsLoss()
    for ep in range(1,epochs+1):
        model.train()
        noise=torch.randn_like(z)*mc["noise_sd"]
        mask=(torch.rand_like(z)<mc["mask_fraction"]).float()
        xin=z*(1-mask)+noise
        rec,logit=model(xin)
        loss=mse(rec,z)
        if cm.any(): loss=loss+mc["classifier_weight"]*bce(logit[cm],yt[cm])
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
    model.eval()
    with torch.no_grad():
        R,L=model(z)
        R=R.detach().cpu().numpy()
        P=torch.sigmoid(L).detach().cpu().numpy()
    rhos=[stats.spearmanr(Z[:,j],R[:,j]).statistic for j in range(Z.shape[1])]
    audit={"seed":seed,"selected_epochs":epochs,
           "all_donor_mean_state_rho":float(np.nanmean(rhos)),
           "all_donor_standardized_rmse":float(np.sqrt(np.mean((R-Z)**2))),
           "auc_secondary":None}
    ok=y>=0
    if ok.sum()>=6 and len(np.unique(y[ok]))==2:
        audit["auc_secondary"]=float(roc_auc_score(y[ok],P[ok]))
    torch.save({"seed":seed,"states":states,"mu":mu,"sd":sd,
                "hidden":mc["hidden"],"latent":mc["latent"],"epochs":epochs,
                "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()}},
               Path(model_dir)/f"MODEL_SEED_{seed}.pt")
    return audit

def load_models(model_dir,cfg):
    import torch
    out=[]
    for seed in cfg["seeds"]:
        ck=torch.load(Path(model_dir)/f"MODEL_SEED_{seed}.pt",map_location="cpu",weights_only=False)
        _,device=torch_setup(seed)
        m=build_net(len(ck["states"]),ck["hidden"],ck["latent"]).to(device)
        m.load_state_dict({k:v.to(device) for k,v in ck["state_dict"].items()}); m.eval()
        out.append({"seed":seed,"model":m,"device":device,"mu":np.asarray(ck["mu"]), "sd":np.asarray(ck["sd"])})
    return out

def model_project(pack,X,batch):
    import torch
    X=np.asarray(X,float); outs=[]; probs=[]
    for a in range(0,len(X),batch):
        b=min(len(X),a+batch)
        z=(X[a:b]-pack["mu"])/pack["sd"]
        t=torch.tensor(z,dtype=torch.float32,device=pack["device"])
        with torch.no_grad():
            r,l=pack["model"](t)
            r=r.detach().cpu().numpy()*pack["sd"]+pack["mu"]
            p=torch.sigmoid(l).detach().cpu().numpy()
        outs.append(r); probs.append(p)
    return np.vstack(outs),np.concatenate(probs)

def simulate(pack,X0,axis_idx,dose_sd,time_steps,human_sd,alpha,schedule,batch):
    X0=np.asarray(X0,float); n=len(X0); k=len(axis_idx)
    F=np.asarray(dose_sd,float)
    if F.ndim==1: F=np.tile(F,(n,1))
    if F.shape!=(n,k): raise ValueError(f"forcing shape {F.shape} != {(n,k)}")
    raw=F*np.asarray(human_sd)[axis_idx][None,:] if k else np.empty((n,0))
    cur=X0.copy()
    if schedule=="pulse" and k:
        for q,j in enumerate(axis_idx): cur[:,j]+=raw[:,q]
    target=X0[:,axis_idx]+raw if schedule=="sustained" and k else None
    for _ in range(int(time_steps)):
        if target is not None: cur[:,axis_idx]=target
        rec,_=model_project(pack,cur,batch)
        cur=cur+alpha*(rec-cur)
        if target is not None: cur[:,axis_idx]=target
    prob=model_project(pack,cur,batch)[1]
    return cur,prob

def sham(pack,X0,time_steps,alpha,batch):
    return simulate(pack,X0,[],np.empty((len(X0),0)),time_steps,np.ones(X0.shape[1]),alpha,"sustained",batch)

@dataclass
class Anchor:
    mu: np.ndarray
    sd: np.ndarray
    centroids: dict
    pca: PCA

def make_anchor(X,groups):
    mu=X.mean(0); sd=pooled_sd(X); Z=(X-mu)/sd
    g=np.asarray([normalize_group(x) for x in groups],object)
    cents={k:Z[g==k].mean(0) for k in ["CONTROL","AAB","T1D"] if np.sum(g==k)>=2}
    pca=PCA(n_components=2,random_state=49).fit(Z)
    return Anchor(mu,sd,cents,pca)

def anchor_metrics(A,Y):
    Z=(np.asarray(Y)-A.mu)/A.sd
    d={f"dist_{g}":np.linalg.norm(Z-c[None,:],axis=1) for g,c in A.centroids.items()}
    keys=list(A.centroids)
    M=np.column_stack([d[f"dist_{g}"] for g in keys])
    d["nearest"]=np.asarray(keys,object)[np.argmin(M,axis=1)]
    pc=A.pca.transform(Z); d["PC1"]=pc[:,0]; d["PC2"]=pc[:,1]
    return d

# -------------------------------------------------
# Stage 1 - model
# -------------------------------------------------
def stage_model(X,meta,group_col,states,cfg,out):
    sd=mkdir(Path(out)/"01_MODEL"); mark=sd/"MODEL.PASS.json"
    if mark.exists() and all((sd/f"MODEL_SEED_{s}.pt").exists() for s in cfg["seeds"]):
        print("STAGE1_MODEL=RESUME_PASS"); return
    audits=[]
    for seed in cfg["seeds"]:
        if check_stop(out): return
        ep,h=select_epochs(X,meta[group_col].values,seed,cfg)
        write_tsv(h,sd/f"EPOCH_SELECTION_SEED_{seed}.tsv")
        a=refit_all(X,meta[group_col].values,states,seed,ep,cfg,sd)
        audits.append(a)
        print(f"[ALL_DONOR_REFIT] seed={seed} ep={ep} rho={a['all_donor_mean_state_rho']:.3f} rmse={a['all_donor_standardized_rmse']:.3f}",flush=True)
    write_tsv(pd.DataFrame(audits),sd/"MODEL_REFIT_AUDIT.tsv")
    atomic_json({"status":"PASS","training_policy":"validation-selected epoch -> all-donor refit",
                 "causal_claim":"FORBIDDEN","time":now()},mark)

# -------------------------------------------------
# Stage 2 - single-axis parts + summaries
# -------------------------------------------------
def stage_single(X,meta,donor_col,group_col,source_col,states,cfg,out,A):
    sd=mkdir(Path(out)/"02_SINGLE_AXIS"); parts=mkdir(sd/"PARTS"); mark=sd/"SINGLE.PASS.json"
    axes=cfg["perturbation_axes"]; dc=cfg["dynamics"]; batch=cfg["virtual_cohort"]["batch"]
    hsd=pooled_sd(X); ai={a:states.index(a) for a in axes}; beta=states.index("BETA_INTEGRITY"); dmg=states.index("DAMAGE_SUS")
    fail_thr=float(np.quantile(X[meta[group_col].map(normalize_group).values=="CONTROL",beta],.05))
    packs=load_models(Path(out)/"01_MODEL",cfg)
    baseM=anchor_metrics(A,X)
    total=len(packs)*len(axes); done=0; t0=time.time()
    for pack in packs:
        sham_cache={t:sham(pack,X,t,dc["default_alpha"],batch)[0] for t in dc["single_time_steps"]}
        for axis in axes:
            part=parts/f"SEED_{pack['seed']}__{axis}.tsv.gz"
            if part.exists():
                done+=1; continue
            rows=[]
            for dose in dc["single_doses_sd"]:
                for tm in dc["single_time_steps"]:
                    Y,p=simulate(pack,X,[ai[axis]],[dose],tm,hsd,dc["default_alpha"],"sustained",batch)
                    S=sham_cache[tm]; E=Y-S; cm=anchor_metrics(A,Y)
                    for i in range(len(X)):
                        r={"seed":pack["seed"],"donor":str(meta.iloc[i][donor_col]),"group":str(meta.iloc[i][group_col]),
                           "source":str(meta.iloc[i][source_col]) if source_col else "NA",
                           "axis":axis,"dose_sd":dose,"time_step":tm,
                           "beta_effect_vs_sham":float(E[i,beta]),"damage_effect_vs_sham":float(E[i,dmg]),
                           "endpoint_beta":float(Y[i,beta]),
                           "new_failure_transition":bool((X[i,beta]>=fail_thr) and (Y[i,beta]<fail_thr)),
                           "disease_prob":float(p[i]),
                           "delta_dist_T1D":float(cm["dist_T1D"][i]-baseM["dist_T1D"][i]),
                           "delta_dist_CONTROL":float(cm["dist_CONTROL"][i]-baseM["dist_CONTROL"][i]),
                           "nearest_endpoint":str(cm["nearest"][i])}
                        for j,s in enumerate(states): r[f"effect_{s}_vs_sham"]=float(E[i,j])
                        rows.append(r)
            pd.DataFrame(rows).to_csv(part,sep="\t",index=False,compression="gzip")
            done+=1
            eta=((time.time()-t0)/max(done,1))*(len(packs)*len(axes)-done)/60
            print(f"[SINGLE_AXIS] {done}/{len(packs)*len(axes)} seed={pack['seed']} axis={axis} ETA_MIN={eta:.1f}",flush=True)
            if check_stop(out): return
    files=sorted(parts.glob("*.tsv.gz"))
    df=pd.concat([pd.read_csv(f,sep="\t") for f in files],ignore_index=True)
    df.to_csv(sd/"SINGLE_AXIS_RAW.tsv.gz",sep="\t",index=False,compression="gzip")
    donor=df.groupby(["donor","axis","dose_sd","time_step"],as_index=False).agg(
        beta_effect=("beta_effect_vs_sham","mean"),damage_effect=("damage_effect_vs_sham","mean"),
        new_failure=("new_failure_transition","mean"),delta_dist_T1D=("delta_dist_T1D","mean"))
    reps=cfg["statistics"]["bootstrap_reps"]; sums=[]
    for (axis,dose,tm),g in donor.groupby(["axis","dose_sd","time_step"]):
        m,l,h=bootstrap_mean_ci(g.beta_effect,reps,49000+tm+int(dose*100))
        dm,dl,dh=bootstrap_mean_ci(g.damage_effect,reps,59000+tm+int(dose*100))
        sums.append({"axis":axis,"dose_sd":dose,"time_step":tm,
                     "mean_beta_effect":m,"beta_ci_low":l,"beta_ci_high":h,
                     "mean_damage_effect":dm,"damage_ci_low":dl,"damage_ci_high":dh,
                     "mean_new_failure_prob":float(g.new_failure.mean()),
                     "mean_delta_dist_T1D":float(g.delta_dist_T1D.mean()),"n_donors":g.donor.nunique()})
    write_tsv(pd.DataFrame(sums),sd/"SINGLE_AXIS_SUMMARY.tsv")
    # Dose slopes at prespecified main time
    main=donor[donor.time_step==dc["main_time_step"]]; slopes=[]
    for axis,gax in main.groupby("axis"):
        vv=[]
        for donor,gd in gax.groupby("donor"):
            xx=np.r_[0.,gd.dose_sd.values.astype(float)]
            yy=np.r_[0.,gd.beta_effect.values.astype(float)]
            o=np.argsort(xx); vv.append(np.polyfit(xx[o],yy[o],1)[0])
        slopes.append({"axis":axis,"median_donor_slope":float(np.median(vv)),
                       "mean_donor_slope":float(np.mean(vv)),"direction_consistency":float(abs(np.mean(np.sign(vv)))),
                       "wilcoxon_p":wilcoxon_zero(vv),"n_donors":len(vv)})
    slopes=pd.DataFrame(slopes); slopes["q"]=bh_fdr(slopes.wilcoxon_p)
    write_tsv(slopes,sd/"DOSE_TREND_INFERENCE.tsv")
    # Response matrix at main condition
    q=df[(df.dose_sd==dc["main_dose_sd"])&(df.time_step==dc["main_time_step"])]
    rr=[]
    for axis,g in q.groupby("axis"):
        for s in states: rr.append({"axis":axis,"output_state":s,"mean_effect_vs_sham":float(g[f"effect_{s}_vs_sham"].mean())})
    write_tsv(pd.DataFrame(rr),sd/"STATE_RESPONSE_MATRIX_MAIN.tsv")
    atomic_json({"status":"PASS","failure_threshold":fail_thr,
                 "failure_definition":"crossing below 5th percentile of HUMAN CONTROL baseline BETA_INTEGRITY",
                 "dose_unit":"pooled human-state SD","time_unit":"model step","effect_reference":"matched same-time sham"},mark)

# -------------------------------------------------
# Stage 3 - all 15 pairs
# -------------------------------------------------
def stage_pairwise(X,meta,donor_col,group_col,states,cfg,out):
    sd=mkdir(Path(out)/"03_PAIRWISE"); parts=mkdir(sd/"PARTS"); mark=sd/"PAIRWISE.PASS.json"
    axes=cfg["perturbation_axes"]; dc=cfg["dynamics"]; batch=cfg["virtual_cohort"]["batch"]
    hsd=pooled_sd(X); ai={a:states.index(a) for a in axes}; beta=states.index("BETA_INTEGRITY"); dmg=states.index("DAMAGE_SUS")
    packs=load_models(Path(out)/"01_MODEL",cfg); pairs=list(itertools.combinations(axes,2)); total=len(packs)*len(pairs); done=0; t0=time.time()
    for pack in packs:
        for a,b in pairs:
            part=parts/f"SEED_{pack['seed']}__{a}__{b}.tsv.gz"
            if part.exists(): done+=1; continue
            rows=[]
            for da in dc["pairwise_doses_sd"]:
                for db in dc["pairwise_doses_sd"]:
                    for tm in dc["pairwise_time_steps"]:
                        S=sham(pack,X,tm,dc["default_alpha"],batch)[0]
                        Ya,_=simulate(pack,X,[ai[a]],[da],tm,hsd,dc["default_alpha"],"sustained",batch)
                        Yb,_=simulate(pack,X,[ai[b]],[db],tm,hsd,dc["default_alpha"],"sustained",batch)
                        Yab,_=simulate(pack,X,[ai[a],ai[b]],[da,db],tm,hsd,dc["default_alpha"],"sustained",batch)
                        ca=-(Ya[:,beta]-S[:,beta]); cb=-(Yb[:,beta]-S[:,beta]); cab=-(Yab[:,beta]-S[:,beta])
                        nonadd=cab-ca-cb; hsa=cab-np.maximum(ca,cb); de=Yab[:,dmg]-S[:,dmg]
                        for i in range(len(X)):
                            rows.append({"seed":pack["seed"],"donor":str(meta.iloc[i][donor_col]),"group":str(meta.iloc[i][group_col]),
                                         "axis_a":a,"axis_b":b,"dose_a_sd":da,"dose_b_sd":db,"time_step":tm,
                                         "collapse_a":float(ca[i]),"collapse_b":float(cb[i]),"collapse_ab":float(cab[i]),
                                         "nonadditivity":float(nonadd[i]),"hsa_excess":float(hsa[i]),"damage_effect_ab_vs_sham":float(de[i])})
            pd.DataFrame(rows).to_csv(part,sep="\t",index=False,compression="gzip")
            done+=1; eta=((time.time()-t0)/max(done,1))*(total-done)/60
            print(f"[PAIRWISE] {done}/{total} seed={pack['seed']} pair={a}+{b} ETA_MIN={eta:.1f}",flush=True)
            if check_stop(out): return
    df=pd.concat([pd.read_csv(f,sep="\t") for f in sorted(parts.glob("*.tsv.gz"))],ignore_index=True)
    df.to_csv(sd/"PAIRWISE_RAW.tsv.gz",sep="\t",index=False,compression="gzip")
    donor=df.groupby(["donor","axis_a","axis_b","dose_a_sd","dose_b_sd","time_step"],as_index=False).agg(
        nonadd=("nonadditivity","mean"),hsa=("hsa_excess","mean"),collapse_ab=("collapse_ab","mean"))
    rows=[]; reps=cfg["statistics"]["bootstrap_reps"]
    for key,g in donor.groupby(["axis_a","axis_b","dose_a_sd","dose_b_sd","time_step"]):
        m,l,h=bootstrap_mean_ci(g.nonadd,reps,49111)
        hm,hl,hh=bootstrap_mean_ci(g.hsa,reps,49112)
        rows.append(dict(zip(["axis_a","axis_b","dose_a_sd","dose_b_sd","time_step"],key),
                         mean_nonadditivity=m,nonadd_ci_low=l,nonadd_ci_high=h,
                         mean_hsa_excess=hm,hsa_ci_low=hl,hsa_ci_high=hh,
                         wilcoxon_p=wilcoxon_zero(g.nonadd),n_donors=g.donor.nunique()))
    s=pd.DataFrame(rows); s["q"]=bh_fdr(s.wilcoxon_p)
    write_tsv(s,sd/"PAIRWISE_SUMMARY.tsv")
    atomic_json({"status":"PASS","pairs":15,
                 "nonadditivity":"collapse_AB - collapse_A - collapse_B; positive indicates supra-additive integrity collapse",
                 "HSA":"collapse_AB - max(collapse_A, collapse_B); positive means combination exceeds strongest single"},mark)

# -------------------------------------------------
# Stage 4 - state migration
# -------------------------------------------------
def stage_migration(X,meta,donor_col,group_col,states,cfg,out,A):
    sd=mkdir(Path(out)/"04_STATE_MIGRATION"); mark=sd/"MIGRATION.PASS.json"
    if mark.exists(): print("STAGE4_MIGRATION=RESUME_PASS"); return
    dc=cfg["dynamics"]; batch=cfg["virtual_cohort"]["batch"]; axes=cfg["perturbation_axes"]
    ai={a:states.index(a) for a in axes}; hsd=pooled_sd(X); packs=load_models(Path(out)/"01_MODEL",cfg)
    g=np.asarray(meta[group_col].map(normalize_group)); ii=np.flatnonzero(g=="CONTROL"); Xc=X[ii]; B=anchor_metrics(A,Xc)
    rows=[]
    for axis in axes:
        Ys=[]
        for pack in packs:
            Y,_=simulate(pack,Xc,[ai[axis]],[dc["main_dose_sd"]],dc["main_time_step"],hsd,dc["default_alpha"],"sustained",batch)
            Ys.append(Y)
        Y=np.mean(Ys,axis=0); M=anchor_metrics(A,Y)
        for k,i in enumerate(ii):
            rows.append({"donor":str(meta.iloc[i][donor_col]),"axis":axis,
                         "baseline_PC1":float(B["PC1"][k]),"baseline_PC2":float(B["PC2"][k]),
                         "endpoint_PC1":float(M["PC1"][k]),"endpoint_PC2":float(M["PC2"][k]),
                         "baseline_nearest":str(B["nearest"][k]),"endpoint_nearest":str(M["nearest"][k]),
                         "delta_dist_T1D":float(M["dist_T1D"][k]-B["dist_T1D"][k]),
                         "delta_dist_CONTROL":float(M["dist_CONTROL"][k]-B["dist_CONTROL"][k])})
    d=pd.DataFrame(rows); write_tsv(d,sd/"CONTROL_ORIGIN_MIGRATION.tsv")
    write_tsv(d.groupby(["axis","baseline_nearest","endpoint_nearest"]).size().rename("n").reset_index(),sd/"CENTROID_TRANSITIONS.tsv")
    # Human PCA points + centroids for figure
    HM=anchor_metrics(A,X)
    hp=pd.DataFrame({"group":g,"PC1":HM["PC1"],"PC2":HM["PC2"]})
    write_tsv(hp,sd/"HUMAN_STATE_SPACE.tsv")
    atomic_json({"status":"PASS","origin":"human CONTROL donors","endpoint":"5-seed ensemble mean",
                 "dose_sd":dc["main_dose_sd"],"time_step":dc["main_time_step"]},mark)

# -------------------------------------------------
# Stage 5 - dynamics sensitivity and sham drift
# -------------------------------------------------
def stage_sensitivity(X,states,cfg,out):
    sd=mkdir(Path(out)/"05_SENSITIVITY"); mark=sd/"SENSITIVITY.PASS.json"
    if mark.exists(): print("STAGE5_SENSITIVITY=RESUME_PASS"); return
    dc=cfg["dynamics"]; batch=cfg["virtual_cohort"]["batch"]; axes=cfg["perturbation_axes"]
    packs=load_models(Path(out)/"01_MODEL",cfg); hsd=pooled_sd(X); ai={a:states.index(a) for a in axes}; beta=states.index("BETA_INTEGRITY")
    rows=[]
    for alpha in dc["sensitivity_alphas"]:
        for sched in dc["sensitivity_schedules"]:
            for axis in axes:
                vv=[]
                for pack in packs:
                    S=sham(pack,X,dc["sensitivity_time_step"],alpha,batch)[0]
                    Y,_=simulate(pack,X,[ai[axis]],[dc["sensitivity_dose_sd"]],dc["sensitivity_time_step"],hsd,alpha,sched,batch)
                    vv.append(Y[:,beta]-S[:,beta])
                v=np.mean(vv,axis=0)
                rows.append({"alpha":alpha,"schedule":sched,"axis":axis,
                             "mean_beta_effect":float(v.mean()),"median_beta_effect":float(np.median(v)),
                             "direction_consistency":float(abs(np.mean(np.sign(v))))})
    s=pd.DataFrame(rows); write_tsv(s,sd/"DYNAMICS_SENSITIVITY.tsv")
    default=s[(s.alpha==dc["default_alpha"])&(s.schedule=="sustained")].set_index("axis")["mean_beta_effect"]
    rr=[]
    for (a,sch),g in s.groupby(["alpha","schedule"]):
        v=g.set_index("axis").reindex(default.index)["mean_beta_effect"]
        rr.append({"alpha":a,"schedule":sch,"rank_spearman_vs_default":float(stats.spearmanr(default.values,v.values).statistic)})
    r=pd.DataFrame(rr); write_tsv(r,sd/"RANK_CONCORDANCE.tsv")
    drift=[]
    for tm in dc["single_time_steps"]:
        for pack in packs:
            S,_=sham(pack,X,tm,dc["default_alpha"],batch)
            Z=(S-X)/hsd
            for j,st in enumerate(states):
                drift.append({"seed":pack["seed"],"time_step":tm,"state":st,
                              "mean_abs_drift_sd":float(np.mean(np.abs(Z[:,j]))),
                              "median_abs_drift_sd":float(np.median(np.abs(Z[:,j])))})
    d=pd.DataFrame(drift); write_tsv(d,sd/"SHAM_DRIFT.tsv")
    t=d[d.time_step==dc["main_time_step"]]
    worst=float(t.groupby("state").median_abs_drift_sd.mean().max())
    minrho=float(r.rank_spearman_vs_default.min())
    atomic_json({"status":"PASS","sham_qc_status":"PASS" if worst<=0.50 else "HOLD",
                 "worst_state_median_abs_drift_sd_at_main_time":worst,
                 "sensitivity_rank_status":"PASS" if minrho>=0.70 else "HOLD",
                 "minimum_rank_spearman_vs_default":minrho,
                 "thresholds_are_QC_only":True},mark)

# -------------------------------------------------
# Stage 6 - 5k matched-norm random directions
# -------------------------------------------------
def stage_random_null(X,states,cfg,out):
    sd=mkdir(Path(out)/"06_RANDOM_DIRECTION_NULL"); mark=sd/"RANDOM_NULL.PASS.json"
    if mark.exists(): print("STAGE6_RANDOM_NULL=RESUME_PASS"); return
    dc=cfg["dynamics"]; batch=cfg["virtual_cohort"]["batch"]; n=cfg["statistics"]["random_direction_null_n"]
    axes=cfg["perturbation_axes"]; idx=[states.index(a) for a in axes]; beta=states.index("BETA_INTEGRITY")
    packs=load_models(Path(out)/"01_MODEL",cfg); hsd=pooled_sd(X)
    rng=np.random.default_rng(4906001)
    R=rng.normal(size=(n,len(idx))); R=R/np.linalg.norm(R,axis=1,keepdims=True)
    vals=np.full(n,np.nan)
    block=50
    for a in range(0,n,block):
        b=min(n,a+block); D=R[a:b]
        Xrep=np.tile(X,(len(D),1)); Frep=np.repeat(D,len(X),axis=0)
        vv=[]
        for pack in packs:
            S=sham(pack,Xrep,dc["main_time_step"],dc["default_alpha"],batch)[0]
            Y,_=simulate(pack,Xrep,idx,Frep,dc["main_time_step"],hsd,dc["default_alpha"],"sustained",batch)
            vv.append((-(Y[:,beta]-S[:,beta])).reshape(len(D),len(X)).mean(1))
        vals[a:b]=np.mean(vv,axis=0)
        if b%500==0 or b==n: print(f"[RANDOM_NULL] {b}/{n}",flush=True)
        if check_stop(out): return
    d=pd.DataFrame(R,columns=[f"dir_{a}" for a in axes]); d["mean_beta_collapse"]=vals; write_tsv(d,sd/"RANDOM_DIRECTION_NULL.tsv")
    rr=[]
    for axis,j in zip(axes,idx):
        z=[]
        for pack in packs:
            S=sham(pack,X,dc["main_time_step"],dc["default_alpha"],batch)[0]
            Y,_=simulate(pack,X,[j],[1.0],dc["main_time_step"],hsd,dc["default_alpha"],"sustained",batch)
            z.append(float(np.mean(-(Y[:,beta]-S[:,beta]))))
        obs=float(np.mean(z)); p=float((1+np.sum(vals>=obs))/(1+len(vals)))
        rr.append({"axis":axis,"observed_mean_beta_collapse":obs,"empirical_p_vs_random_direction":p})
    rr=pd.DataFrame(rr); rr["q"]=bh_fdr(rr.empirical_p_vs_random_direction); write_tsv(rr,sd/"AXIS_VS_RANDOM_DIRECTION_NULL.tsv")
    atomic_json({"status":"PASS","n":n,"random_vector_norm":"1.0 in 6-axis human-SD space",
                 "comparison":"axis-aligned +1 SD perturbation at main model step"},mark)

# -------------------------------------------------
# Stage 7 - 100k virtual beta-cell states
# -------------------------------------------------
def copula_sample(Xg,n,rng):
    n0,p=Xg.shape; Z=np.empty_like(Xg,float); sc=[]
    for j in range(p):
        ranks=stats.rankdata(Xg[:,j],method="average")
        u=np.clip((ranks-.5)/n0,1e-4,1-1e-4)
        Z[:,j]=stats.norm.ppf(u); sc.append(np.sort(Xg[:,j]))
    cov=LedoitWolf().fit(Z).covariance_
    zz=rng.multivariate_normal(np.zeros(p),cov,size=n); u=stats.norm.cdf(zz)
    out=np.empty((n,p))
    for j in range(p): out[:,j]=np.quantile(sc[j],u[:,j],method="linear")
    return out

def stage_virtual(X,meta,group_col,states,cfg,out,A):
    sd=mkdir(Path(out)/"07_VIRTUAL_COHORT"); mark=sd/"VIRTUAL.PASS.json"
    N=cfg["virtual_cohort"]["n"]; full=sd/f"VIRTUAL_COHORT_{N}.csv.gz"
    if mark.exists() and full.exists(): print("STAGE7_VIRTUAL=RESUME_PASS"); return
    vc=cfg["virtual_cohort"]; dc=cfg["dynamics"]; axes=cfg["perturbation_axes"]; batch=vc["batch"]
    g=np.asarray(meta[group_col].map(normalize_group)); rng=np.random.default_rng(4907001)
    counts=np.array([np.sum(g==x) for x in ["CONTROL","AAB","T1D"]],float); prop=counts/counts.sum()
    ns=np.floor(prop*N).astype(int); ns[0]+=N-ns.sum()
    V=[]; lab=[]
    for grp,n in zip(["CONTROL","AAB","T1D"],ns):
        V.append(copula_sample(X[g==grp],int(n),rng)); lab.extend([grp]*int(n))
    V=np.vstack(V); lab=np.asarray(lab,object); o=rng.permutation(N); V=V[o]; lab=lab[o]
    qc=[]
    for grp in ["CONTROL","AAB","T1D"]:
        H=X[g==grp]; S=V[lab==grp]
        for j,st in enumerate(states):
            qc.append({"group":grp,"state":st,"human_median":float(np.median(H[:,j])),
                       "virtual_median":float(np.median(S[:,j])),
                       "human_iqr":float(np.quantile(H[:,j],.75)-np.quantile(H[:,j],.25)),
                       "virtual_iqr":float(np.quantile(S[:,j],.75)-np.quantile(S[:,j],.25)),
                       "wasserstein":float(stats.wasserstein_distance(H[:,j],S[:,j]))})
    write_tsv(pd.DataFrame(qc),sd/"BASELINE_GENERATOR_QC.tsv")
    exposure=qmc.LatinHypercube(d=len(axes),seed=4907002).random(N)*vc["dose_max_sd"]
    packs=load_models(Path(out)/"01_MODEL",cfg); hsd=pooled_sd(X); idx=[states.index(a) for a in axes]
    beta=states.index("BETA_INTEGRITY"); dmg=states.index("DAMAGE_SUS")
    fail_thr=float(np.quantile(X[g=="CONTROL",beta],.05)); baseM=anchor_metrics(A,V)
    BE=np.zeros((len(packs),N),np.float32); DE=np.zeros_like(BE); FC=np.zeros_like(BE); DT=np.zeros_like(BE)
    for k,pack in enumerate(packs):
        print(f"[VIRTUAL_100K] seed={pack['seed']}",flush=True)
        for a in range(0,N,batch):
            b=min(N,a+batch); Xb=V[a:b]; Fb=exposure[a:b]
            S=sham(pack,Xb,vc["time_step"],dc["default_alpha"],batch)[0]
            Y,_=simulate(pack,Xb,idx,Fb,vc["time_step"],hsd,dc["default_alpha"],"sustained",batch)
            BE[k,a:b]=Y[:,beta]-S[:,beta]; DE[k,a:b]=Y[:,dmg]-S[:,dmg]
            FC[k,a:b]=((Xb[:,beta]>=fail_thr)&(Y[:,beta]<fail_thr)).astype(np.float32)
            M=anchor_metrics(A,Y); DT[k,a:b]=M["dist_T1D"]-baseM["dist_T1D"][a:b]
            if b%25000==0 or b==N: print(f"[VIRTUAL_100K] seed={pack['seed']} {b}/{N}",flush=True)
            if check_stop(out): return
    nfail=FC.sum(0).astype(int)
    cat=np.where(nfail==0,"NO_FAILURE",np.where(nfail==len(packs),"CONSISTENT_FAILURE","SEED_MIXED"))
    df=pd.DataFrame({"baseline_group":lab,"baseline_beta_integrity":V[:,beta],
                     "mean_beta_effect_vs_sham":BE.mean(0),"sd_beta_effect_across_seeds":BE.std(0),
                     "mean_damage_effect_vs_sham":DE.mean(0),"mean_delta_dist_T1D":DT.mean(0),
                     "failure_seed_count":nfail,"failure_category":cat})
    for j,a in enumerate(axes): df[f"dose_{a}_sd"]=exposure[:,j]
    df.to_csv(full,index=False,compression="gzip")
    prev=df.sample(min(vc["preview_n"],N),random_state=49); write_tsv(prev,sd/"VIRTUAL_COHORT_PREVIEW.tsv")
    sm=df.groupby("failure_category").size().rename("n").reset_index(); sm["fraction"]=sm.n/N; write_tsv(sm,sd/"FAILURE_CATEGORY_SUMMARY.tsv")
    rr=[]
    for a in axes:
        rho,p=stats.spearmanr(df[f"dose_{a}_sd"],df.mean_beta_effect_vs_sham)
        rr.append({"axis":a,"rho_dose_vs_beta_effect":rho,"p_descriptive":p})
    rr=pd.DataFrame(rr); rr["q_descriptive"]=bh_fdr(rr.p_descriptive); write_tsv(rr,sd/"EXPOSURE_RESPONSE_ASSOCIATIONS.tsv")
    atomic_json({"status":"PASS","n":N,"entity":"virtual beta-cell state-space samples, NOT real patients",
                 "baseline_generator":"group-specific empirical Gaussian copula + Ledoit-Wolf latent covariance",
                 "perturbation_sampling":"6D Latin hypercube 0..2 pooled-human-SD per axis",
                 "failure_definition":"new crossing below human CONTROL 5th percentile BETA_INTEGRITY",
                 "seed_consensus":"0/5 no failure; 1-4/5 seed mixed; 5/5 consistent failure"},mark)

# -------------------------------------------------
# Stage 8 - automatic Nature-style figures
# -------------------------------------------------
def save3(fig,stem,dpi):
    import matplotlib.pyplot as plt
    stem=Path(stem)
    fig.savefig(stem.with_suffix(".png"),dpi=dpi,bbox_inches="tight",facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"),bbox_inches="tight",facecolor="white")
    fig.savefig(stem.with_suffix(".svg"),bbox_inches="tight",facecolor="white")
    plt.close(fig)

def panel(ax,lab):
    ax.text(-.14,1.08,lab,transform=ax.transAxes,fontsize=26,fontweight="bold",va="top")

def stage_figures(X,meta,group_col,states,cfg,out,A):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fs=cfg["figure"]["font_size"]; dpi=cfg["figure"]["dpi"]
    plt.rcParams.update({"font.size":fs,"axes.titlesize":fs,"axes.labelsize":fs,
                         "xtick.labelsize":17,"ytick.labelsize":17,"legend.fontsize":16,
                         "pdf.fonttype":42,"svg.fonttype":"none","axes.linewidth":1.2})
    fd=mkdir(Path(out)/"08_FIGURES")
    single=pd.read_csv(Path(out)/"02_SINGLE_AXIS"/"SINGLE_AXIS_SUMMARY.tsv",sep="\t")
    resp=pd.read_csv(Path(out)/"02_SINGLE_AXIS"/"STATE_RESPONSE_MATRIX_MAIN.tsv",sep="\t")
    pair=pd.read_csv(Path(out)/"03_PAIRWISE"/"PAIRWISE_SUMMARY.tsv",sep="\t")
    mig=pd.read_csv(Path(out)/"04_STATE_MIGRATION"/"CONTROL_ORIGIN_MIGRATION.tsv",sep="\t")
    hp=pd.read_csv(Path(out)/"04_STATE_MIGRATION"/"HUMAN_STATE_SPACE.tsv",sep="\t")
    sens=pd.read_csv(Path(out)/"05_SENSITIVITY"/"RANK_CONCORDANCE.tsv",sep="\t")
    drift=pd.read_csv(Path(out)/"05_SENSITIVITY"/"SHAM_DRIFT.tsv",sep="\t")
    null=pd.read_csv(Path(out)/"06_RANDOM_DIRECTION_NULL"/"RANDOM_DIRECTION_NULL.tsv",sep="\t")
    null_axis=pd.read_csv(Path(out)/"06_RANDOM_DIRECTION_NULL"/"AXIS_VS_RANDOM_DIRECTION_NULL.tsv",sep="\t")
    vc=pd.read_csv(Path(out)/"07_VIRTUAL_COHORT"/"VIRTUAL_COHORT_PREVIEW.tsv",sep="\t")
    vcat=pd.read_csv(Path(out)/"07_VIRTUAL_COHORT"/"FAILURE_CATEGORY_SUMMARY.tsv",sep="\t")
    vassoc=pd.read_csv(Path(out)/"07_VIRTUAL_COHORT"/"EXPOSURE_RESPONSE_ASSOCIATIONS.tsv",sep="\t")
    vqc=pd.read_csv(Path(out)/"07_VIRTUAL_COHORT"/"BASELINE_GENERATOR_QC.tsv",sep="\t")
    dc=cfg["dynamics"]; axes=cfg["perturbation_axes"]

    # ---------------- Main Fig.2 a-f ----------------
    fig=plt.figure(figsize=(28,22))
    gs=fig.add_gridspec(3,2,hspace=.38,wspace=.26)

    # a framework
    ax=fig.add_subplot(gs[0,0]); panel(ax,"a"); ax.axis("off")
    ax.set_title("Human-anchored virtual β-cell perturbation engine",fontweight="bold",pad=10)
    boxes=[
        (.04,.68,.26,.18,"Human locked\n7-state space"),
        (.37,.68,.26,.18,"5-seed manifold\nensemble"),
        (.70,.68,.26,.18,"Sham-matched\nperturbation"),
        (.20,.27,.26,.20,"6 axes × dose ×\nmodel step"),
        (.55,.27,.26,.20,"Integrity, damage,\nstate migration")
    ]
    for x,y,w,h,t in boxes:
        p=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.02,rounding_size=.025",
                         transform=ax.transAxes,fill=False,lw=2)
        ax.add_patch(p); ax.text(x+w/2,y+h/2,t,ha="center",va="center",transform=ax.transAxes,fontsize=19)
    for a0,b0 in [((.30,.77),(.37,.77)),((.63,.77),(.70,.77)),((.83,.68),(.68,.47)),((.55,.37),(.46,.37))]:
        ax.annotate("",xy=b0,xytext=a0,xycoords=ax.transAxes,arrowprops=dict(arrowstyle="-|>",lw=2))
    ax.text(.50,.08,"Dose = pooled human-state SD units; time = model steps; all effects = matched sham-corrected",
            ha="center",va="center",transform=ax.transAxes,fontsize=16)

    # b dose-response heatmap at main t
    ax=fig.add_subplot(gs[0,1]); panel(ax,"b")
    b=single[single.time_step==dc["main_time_step"]].pivot(index="axis",columns="dose_sd",values="mean_beta_effect").reindex(axes)
    M=b.to_numpy(float)
    im=ax.imshow(M,aspect="auto",interpolation="nearest")
    ax.set_yticks(range(len(axes)),[x.replace("_"," ") for x in axes])
    ax.set_xticks(range(len(b.columns)),[f"{x:g}" for x in b.columns])
    ax.set_xlabel("Perturbation dose (human SD)")
    ax.set_title(f"β-cell integrity response at model step {dc['main_time_step']}",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04); cb.set_label("ΔBETA_INTEGRITY vs sham")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j,i,f"{M[i,j]:.2f}",ha="center",va="center",fontsize=13)

    # c time courses at 1 SD
    ax=fig.add_subplot(gs[1,0]); panel(ax,"c")
    c=single[single.dose_sd==dc["main_dose_sd"]]
    for a,g in c.groupby("axis"):
        g=g.sort_values("time_step")
        ax.plot(g.time_step,g.mean_beta_effect,marker="o",lw=2,label=a.replace("_"," "))
        ax.fill_between(g.time_step,g.beta_ci_low,g.beta_ci_high,alpha=.08)
    ax.axhline(0,ls="--",lw=1)
    ax.set_xlabel("Model step"); ax.set_ylabel("ΔBETA_INTEGRITY vs sham")
    ax.set_title("Step-resolved integrity trajectories",fontweight="bold")
    ax.legend(frameon=False,ncol=2,fontsize=13)
    ax.spines[["top","right"]].set_visible(False)

    # d PCA state migration
    ax=fig.add_subplot(gs[1,1]); panel(ax,"d")
    for g,gg in hp.groupby("group"):
        ax.scatter(gg.PC1,gg.PC2,s=28,alpha=.30,label=f"Human {g}")
    human_cent=hp.groupby("group")[["PC1","PC2"]].mean()
    for g,r in human_cent.iterrows():
        ax.scatter(r.PC1,r.PC2,s=180,marker="X")
        ax.text(r.PC1,r.PC2,g,fontsize=14,ha="left",va="bottom")
    for a,g in mig.groupby("axis"):
        x0=g.baseline_PC1.mean(); y0=g.baseline_PC2.mean(); x1=g.endpoint_PC1.mean(); y1=g.endpoint_PC2.mean()
        ax.annotate("",xy=(x1,y1),xytext=(x0,y0),arrowprops=dict(arrowstyle="-|>",lw=2))
        ax.text(x1,y1,a.replace("_"," "),fontsize=12)
    ax.set_xlabel("Human-state PCA1"); ax.set_ylabel("Human-state PCA2")
    ax.set_title("Control-origin virtual state migration",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)

    # e pairwise interaction matrix main dose/time
    ax=fig.add_subplot(gs[2,0]); panel(ax,"e")
    e=pair[(pair.dose_a_sd==dc["main_dose_sd"])&(pair.dose_b_sd==dc["main_dose_sd"])&(pair.time_step==dc["main_time_step"])]
    mat=np.full((len(axes),len(axes)),np.nan)
    for _,r in e.iterrows():
        i=axes.index(r.axis_a); j=axes.index(r.axis_b); mat[i,j]=mat[j,i]=r.mean_nonadditivity
    np.fill_diagonal(mat,0)
    im=ax.imshow(mat,interpolation="nearest")
    ax.set_xticks(range(len(axes)),[a.replace("_"," ") for a in axes],rotation=35,ha="right")
    ax.set_yticks(range(len(axes)),[a.replace("_"," ") for a in axes])
    ax.set_title("Pairwise non-additive integrity collapse",fontweight="bold")
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.04); cb.set_label("Interaction excess")
    for i in range(len(axes)):
        for j in range(len(axes)):
            if np.isfinite(mat[i,j]): ax.text(j,i,f"{mat[i,j]:.2f}",ha="center",va="center",fontsize=11)

    # f virtual cohort
    ax=fig.add_subplot(gs[2,1]); panel(ax,"f")
    cats=["NO_FAILURE","SEED_MIXED","CONSISTENT_FAILURE"]
    for cat,g in vc.groupby("failure_category"):
        ax.scatter(g.baseline_beta_integrity,g.mean_beta_effect_vs_sham,s=11,alpha=.28,label=cat.replace("_"," "))
    ax.axhline(0,ls="--",lw=1)
    ax.set_xlabel("Baseline BETA_INTEGRITY")
    ax.set_ylabel("Mean ΔBETA_INTEGRITY vs sham")
    ax.set_title("100,000-state virtual β-cell stress space",fontweight="bold")
    fr={r.failure_category:r.fraction for _,r in vcat.iterrows()}
    txt="\n".join([f"{c.replace('_',' ').title()}: {100*fr.get(c,0):.1f}%" for c in cats])
    ax.text(.03,.97,txt,transform=ax.transAxes,va="top",fontsize=14,
            bbox=dict(boxstyle="round,pad=.3",fc="white",ec=".7"))
    ax.legend(frameon=False,fontsize=12)
    ax.spines[["top","right"]].set_visible(False)

    fig.suptitle("Fig. 2 | Dose- and step-resolved virtual β-cell perturbation reveals multi-axis state transitions",
                 y=.997,fontsize=27,fontweight="bold")
    save3(fig,fd/"FIG2_MAIN_VIRTUAL_BETA_CELL_PERTURBATION",dpi)

    # ---------------- Supplementary S4: model + QC ----------------
    fig,axs=plt.subplots(2,2,figsize=(24,17))
    audit=pd.read_csv(Path(out)/"01_MODEL"/"MODEL_REFIT_AUDIT.tsv",sep="\t")
    ax=axs[0,0]; panel(ax,"a")
    ax.bar(np.arange(len(audit)),audit.all_donor_mean_state_rho)
    ax.set_xticks(np.arange(len(audit)),audit.seed.astype(str)); ax.set_ylim(0,1)
    ax.set_ylabel("Mean state Spearman ρ"); ax.set_xlabel("Seed"); ax.set_title("All-donor refit fidelity",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[0,1]; panel(ax,"b")
    q=drift.groupby(["time_step","state"],as_index=False).median_abs_drift_sd.mean()
    for st,g in q.groupby("state"): ax.plot(g.time_step,g.median_abs_drift_sd,marker="o",label=st.replace("_"," "))
    ax.axhline(.5,ls="--",lw=1); ax.set_xlabel("Model step"); ax.set_ylabel("Median |sham drift| (human SD)")
    ax.set_title("Matched-sham stability",fontweight="bold"); ax.legend(frameon=False,ncol=2,fontsize=11)
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[1,0]; panel(ax,"c")
    labels=[f"α={r.alpha:g}\n{r.schedule}" for _,r in sens.iterrows()]
    ax.bar(np.arange(len(sens)),sens.rank_spearman_vs_default)
    ax.axhline(.7,ls="--",lw=1); ax.set_xticks(np.arange(len(sens)),labels,rotation=30,ha="right")
    ax.set_ylim(-1,1); ax.set_ylabel("Rank ρ vs default"); ax.set_title("Dynamics sensitivity",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[1,1]; panel(ax,"d")
    ax.hist(null.mean_beta_collapse,bins=60,density=True,alpha=.7)
    for _,r in null_axis.iterrows(): ax.axvline(r.observed_mean_beta_collapse,lw=1.4)
    ax.set_xlabel("Mean β-integrity collapse"); ax.set_ylabel("Density")
    ax.set_title("5,000 matched-norm random-direction nulls",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Supplementary Fig. S4 | Model fidelity, sham stability and perturbation-null controls",y=.995,fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.97]); save3(fig,fd/"SUPPLEMENTARY_FIGURE_S4_MODEL_QC",dpi)

    # ---------------- Supplementary S5: all dose x time heatmaps ----------------
    fig,axs=plt.subplots(2,3,figsize=(25,16)); axs=axs.ravel()
    for k,a in enumerate(axes):
        ax=axs[k]; panel(ax,chr(ord("a")+k))
        z=single[single.axis==a].pivot(index="dose_sd",columns="time_step",values="mean_beta_effect")
        M=z.to_numpy()
        im=ax.imshow(M,aspect="auto",origin="lower",interpolation="nearest")
        ax.set_yticks(range(len(z.index)),[f"{x:g}" for x in z.index]); ax.set_xticks(range(len(z.columns)),[str(x) for x in z.columns])
        ax.set_xlabel("Model step"); ax.set_ylabel("Dose (human SD)")
        ax.set_title(a.replace("_"," "),fontweight="bold")
        fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    fig.suptitle("Supplementary Fig. S5 | Full single-axis dose × step β-integrity response surfaces",y=.995,fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.97]); save3(fig,fd/"SUPPLEMENTARY_FIGURE_S5_FULL_DOSE_TIME",dpi)

    # ---------------- Supplementary S6: state response + interaction significance ----------------
    fig,axs=plt.subplots(1,2,figsize=(25,10))
    ax=axs[0]; panel(ax,"a")
    R=resp.pivot(index="axis",columns="output_state",values="mean_effect_vs_sham").reindex(axes)
    im=ax.imshow(R.to_numpy(),aspect="auto",interpolation="nearest")
    ax.set_yticks(range(len(R.index)),[x.replace("_"," ") for x in R.index])
    ax.set_xticks(range(len(R.columns)),[x.replace("_"," ") for x in R.columns],rotation=35,ha="right")
    ax.set_title("Cross-state response matrix",fontweight="bold"); fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    ax=axs[1]; panel(ax,"b")
    pe=e.sort_values("mean_nonadditivity",ascending=False).copy()
    lab=[f"{a.replace('_',' ')} + {b.replace('_',' ')}" for a,b in zip(pe.axis_a,pe.axis_b)]
    ax.barh(np.arange(len(pe))[::-1],pe.mean_nonadditivity)
    ax.set_yticks(np.arange(len(pe))[::-1],lab); ax.axvline(0,ls="--",lw=1)
    for i,(_,r) in enumerate(pe.iterrows()):
        y=len(pe)-1-i; ax.text(r.mean_nonadditivity,y,f" q={r.q:.3g}",va="center",fontsize=12)
    ax.set_xlabel("Non-additive integrity collapse"); ax.set_title("All 15 interactions at main condition",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Supplementary Fig. S6 | Cross-state propagation and pairwise interaction landscape",y=.995,fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.96]); save3(fig,fd/"SUPPLEMENTARY_FIGURE_S6_INTERACTION_DETAIL",dpi)

    # ---------------- Supplementary S7: migration detail ----------------
    fig,axs=plt.subplots(1,2,figsize=(24,10))
    ax=axs[0]; panel(ax,"a")
    for a,g in mig.groupby("axis"):
        ax.scatter(np.full(len(g),axes.index(a)),g.delta_dist_T1D,s=28,alpha=.45)
        ax.plot([axes.index(a)-.18,axes.index(a)+.18],[np.median(g.delta_dist_T1D)]*2,lw=3)
    ax.axhline(0,ls="--",lw=1); ax.set_xticks(range(len(axes)),[a.replace("_"," ") for a in axes],rotation=30,ha="right")
    ax.set_ylabel("Δ distance to human T1D centroid"); ax.set_title("Donor-level T1D-directed migration",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[1]; panel(ax,"b")
    tr=pd.read_csv(Path(out)/"04_STATE_MIGRATION"/"CENTROID_TRANSITIONS.tsv",sep="\t")
    piv=tr.pivot_table(index="axis",columns="endpoint_nearest",values="n",aggfunc="sum",fill_value=0).reindex(axes).fillna(0)
    im=ax.imshow(piv.to_numpy(),aspect="auto",interpolation="nearest")
    ax.set_yticks(range(len(piv.index)),[a.replace("_"," ") for a in piv.index])
    ax.set_xticks(range(len(piv.columns)),piv.columns)
    ax.set_title("Nearest-centroid endpoint transitions",fontweight="bold")
    fig.colorbar(im,ax=ax,fraction=.046,pad=.04)
    fig.suptitle("Supplementary Fig. S7 | Human-centroid anchored virtual state migration",y=.995,fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.96]); save3(fig,fd/"SUPPLEMENTARY_FIGURE_S7_STATE_MIGRATION",dpi)

    # ---------------- Supplementary S8: 100k virtual cohort QC ----------------
    fig,axs=plt.subplots(1,3,figsize=(27,9.5))
    ax=axs[0]; panel(ax,"a")
    z=vqc.groupby("state").wasserstein.mean().sort_values()
    ax.barh(np.arange(len(z)),z.values); ax.set_yticks(np.arange(len(z)),[x.replace("_"," ") for x in z.index])
    ax.set_xlabel("Mean Wasserstein distance"); ax.set_title("Baseline generator fidelity",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[1]; panel(ax,"b")
    ax.bar(np.arange(len(vcat)),100*vcat.fraction); ax.set_xticks(np.arange(len(vcat)),[x.replace("_","\n") for x in vcat.failure_category])
    ax.set_ylabel("Virtual states (%)"); ax.set_title("5-seed failure consensus",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    ax=axs[2]; panel(ax,"c")
    va=vassoc.sort_values("rho_dose_vs_beta_effect")
    ax.barh(np.arange(len(va)),va.rho_dose_vs_beta_effect); ax.axvline(0,ls="--",lw=1)
    ax.set_yticks(np.arange(len(va)),[a.replace("_"," ") for a in va.axis])
    ax.set_xlabel("Spearman ρ: dose vs ΔBETA_INTEGRITY"); ax.set_title("Virtual stress-space drivers",fontweight="bold")
    ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("Supplementary Fig. S8 | 100,000-state virtual β-cell cohort generation and stress response",y=.995,fontweight="bold")
    fig.tight_layout(rect=[0,0,1,.96]); save3(fig,fd/"SUPPLEMENTARY_FIGURE_S8_VIRTUAL_100K",dpi)

    # legends
    legend=f"""Fig. 2 | Dose- and step-resolved virtual β-cell perturbation reveals multi-axis state transitions.
a, Human-data anchored perturbation framework. The seven-state β-cell representation was modeled with a five-seed denoising manifold ensemble. Six disease-relevant axes were perturbed in pooled human-state SD units and propagated for prespecified model steps; all reported perturbation effects were corrected against a matched same-seed, same-donor, same-time sham trajectory. b, Mean change in BETA_INTEGRITY across single-axis perturbation doses at model step {dc['main_time_step']}. c, Step-resolved BETA_INTEGRITY trajectories at {dc['main_dose_sd']} human-SD perturbation. Lines denote donor- and seed-averaged effects and shaded intervals denote donor-level bootstrap 95% CIs. d, Human-state PCA embedding showing ensemble-mean migration of virtual β-cells initialized from human control donors. Human Control, AAb+ and T1D centroids provide fixed anchors. e, Pairwise non-additive BETA_INTEGRITY collapse for all 15 perturbation pairs at {dc['main_dose_sd']} SD per axis and model step {dc['main_time_step']}; positive values indicate collapse exceeding the sum of matched single-axis effects. f, Stress-response landscape in 100,000 virtual β-cell state-space samples generated from group-specific empirical Gaussian copulas and perturbed across six axes by Latin-hypercube sampling. Failure categories represent consensus across five independently fitted manifold models. These are model-generated β-cell state-space samples and are not synthetic clinical patients.
"""
    (fd/"FIG2_LEGEND_DRAFT.txt").write_text(legend,encoding="utf-8")
    supp="""Supplementary Fig. S4 | Model fidelity, sham stability and perturbation-null controls.
Supplementary Fig. S5 | Complete dose-by-model-step response surfaces for each single perturbation axis.
Supplementary Fig. S6 | Cross-state propagation and the complete pairwise interaction landscape.
Supplementary Fig. S7 | Donor-level human-centroid anchored state migration.
Supplementary Fig. S8 | Quality control and response analysis for the 100,000-state virtual β-cell cohort.
"""
    (fd/"SUPPLEMENTARY_FIGURE_LEGENDS_DRAFT.txt").write_text(supp,encoding="utf-8")
    atomic_json({"status":"PASS","main_figure":"FIG2_MAIN_VIRTUAL_BETA_CELL_PERTURBATION",
                 "supplementary":["S4_MODEL_QC","S5_FULL_DOSE_TIME","S6_INTERACTION_DETAIL","S7_STATE_MIGRATION","S8_VIRTUAL_100K"],
                 "formats":["PNG_600dpi","PDF_vector","SVG_vector"]},fd/"FIGURE_BUILD.PASS.json")

# -------------------------------------------------
# Final audit
# -------------------------------------------------
def final_audit(input_file,meta,X,donor,group,source,states,cfg,out):
    qc={}
    for p in ["01_MODEL/MODEL.PASS.json","02_SINGLE_AXIS/SINGLE.PASS.json","03_PAIRWISE/PAIRWISE.PASS.json",
              "04_STATE_MIGRATION/MIGRATION.PASS.json","05_SENSITIVITY/SENSITIVITY.PASS.json",
              "06_RANDOM_DIRECTION_NULL/RANDOM_NULL.PASS.json","07_VIRTUAL_COHORT/VIRTUAL.PASS.json",
              "08_FIGURES/FIGURE_BUILD.PASS.json"]:
        f=Path(out)/p; qc[p]=json.loads(f.read_text()) if f.exists() else {"status":"MISSING"}
    sens=qc.get("05_SENSITIVITY/SENSITIVITY.PASS.json",{})
    final="PASS_DEEP_VIRTUAL_CELL_ANALYSIS"
    if sens.get("sham_qc_status")=="HOLD" or sens.get("sensitivity_rank_status")=="HOLD":
        final="COMPLETE_WITH_MODEL_SENSITIVITY_HOLD"
    audit={"pipeline":"C17_49","time":now(),"input":str(input_file),"input_sha256":file_sha256(input_file),
           "n_donors":len(meta),"states":states,"group_counts":meta[group].value_counts().to_dict(),
           "source_counts":meta[source].value_counts().to_dict() if source else {},
           "gpu":gpu_info(),"config":cfg,"stages":qc,"FINAL_STATUS":final,
           "interpretation_limit":"Human-data-anchored manifold perturbation; model-based mechanistic hypothesis, not biochemical causality."}
    atomic_json(audit,Path(out)/"C17_49_FINAL_AUDIT.json")
    (Path(out)/"C17_49_FINAL_STATUS.txt").write_text(final+"\n",encoding="utf-8")
    return final

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--result",required=True)
    ap.add_argument("--out",required=True)
    ap.add_argument("--config",required=True)
    args=ap.parse_args()
    cfg=json.loads(Path(args.config).read_text(encoding="utf-8"))
    out=mkdir(args.out)
    meta,X,donor,group,source,input_file=load_input(args.result,cfg)
    states=cfg["states"]; A=make_anchor(X,meta[group].values)

    print("="*118)
    print("C17_49 | FIG2 DEEP VIRTUAL BETA-CELL PERTURBATION")
    print("="*118)
    print(f"INPUT={input_file}")
    print(f"DONORS={len(meta)} | GROUPS={meta[group].value_counts().to_dict()} | STATES={len(states)}")
    print(f"SEEDS={cfg['seeds']} | {gpu_info()}")
    print(f"SINGLE=6 axes x 4 doses x 6 steps x 5 seeds x {len(meta)} donors")
    print(f"PAIRWISE=15 pairs x 3x3 doses x 3 steps x 5 seeds x {len(meta)} donors")
    print(f"RANDOM_DIRECTION_NULL={cfg['statistics']['random_direction_null_n']:,}")
    print(f"VIRTUAL_BETA_CELL_STATES={cfg['virtual_cohort']['n']:,}")
    print("TIME_UNIT=MODEL_STEPS | DOSE_UNIT=POOLED_HUMAN_STATE_SD")
    print("SHAM_CORRECTION=MANDATORY | AUC_FORCING=FORBIDDEN | CAUSAL_OVERCLAIM=FORBIDDEN")
    print("="*118)

    try:
        stage_model(X,meta,group,states,cfg,out)
        if check_stop(out): raise KeyboardInterrupt
        stage_single(X,meta,donor,group,source,states,cfg,out,A)
        if check_stop(out): raise KeyboardInterrupt
        stage_pairwise(X,meta,donor,group,states,cfg,out)
        if check_stop(out): raise KeyboardInterrupt
        stage_migration(X,meta,donor,group,states,cfg,out,A)
        if check_stop(out): raise KeyboardInterrupt
        stage_sensitivity(X,states,cfg,out)
        if check_stop(out): raise KeyboardInterrupt
        stage_random_null(X,states,cfg,out)
        if check_stop(out): raise KeyboardInterrupt
        stage_virtual(X,meta,group,states,cfg,out,A)
        if check_stop(out): raise KeyboardInterrupt
        stage_figures(X,meta,group,states,cfg,out,A)
        final=final_audit(input_file,meta,X,donor,group,source,states,cfg,out)
        print("="*118); print(f"C17_49_EXIT_CODE=0"); print(f"FINAL_STATUS={final}"); print(f"RESULTS={out}"); print("="*118)
    except KeyboardInterrupt:
        atomic_json({"status":"SAFE_STOP","time":now()},Path(out)/"SAFE_STOP.json")
        print(f"SAFE_STOP=COMPLETE | RESUME_BY_RERUNNING_SAME_LAUNCHER | RESULTS={out}")
        sys.exit(130)
    except Exception:
        err=traceback.format_exc()
        (Path(out)/"C17_49_FATAL_ERROR.log").write_text(err,encoding="utf-8")
        print(err,file=sys.stderr)
        print(f"FATAL_ERROR_LOG={Path(out)/'C17_49_FATAL_ERROR.log'}",file=sys.stderr)
        sys.exit(1)

if __name__=="__main__":
    main()
