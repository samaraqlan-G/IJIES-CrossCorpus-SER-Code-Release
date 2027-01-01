#!/usr/bin/env python3
"""
IJIES Paper 2 — R1.3 exact UAR tie audit.

Purpose:
- Reuse the frozen Stage-A and Stage-B prediction files.
- Reuse the ORIGINAL Monte Carlo random-number sequence.
- Change only the UAR extremeness comparison from floating-point UAR values
  to an exact class-count integer statistic with fixed class denominators.
- Report extreme-draw counts b, raw Monte Carlo p=(1+b)/(B+1), and Holm p.

For Macro-F1, the original paired prediction-swap procedure is retained.
Ties enter the two-sided test inclusively through |T_perm| >= |T_obs|.
The audit confirmed zero numeric-equality boundary ties in all eight
Stage x target Macro-F1 tests.

This script performs ANALYSIS ONLY. It does not train, select, or modify models.
"""
from pathlib import Path
import argparse, hashlib, math
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

TARGETS = ["maleo","ravdess","cremad","emodb"]
SEEDS = [42,52,62]
SUBSETS = [1001,1002,1003]
C = 6

def stable_int_seed(*parts):
    raw = "|".join(map(str,parts)).encode("utf-8")
    return int(hashlib.sha256(raw).hexdigest()[:8],16)

def holm(p):
    p=np.asarray(p,float); order=np.argsort(p); out=np.empty(len(p)); run=0.0
    for rank,i in enumerate(order):
        run=max(run,(len(p)-rank)*p[i]); out[i]=min(1.0,run)
    return out

def load_stage_a(root,target):
    return [pd.read_csv(root/"frozen_predictions"/f"A_{target}_{s}.csv") for s in SEEDS]

def load_stage_b(root,target):
    return [pd.read_csv(root/"frozen_predictions"/f"B_{target}_{q}_{s}.csv")
            for q in SUBSETS for s in SEEDS]

def exact_uar(frames,src_col,tgt_col,rng_seed,reps):
    y=frames[0]["true_class_index"].to_numpy(int)
    base=frames[0]["canonical_path"].astype(str).tolist()
    for d in frames[1:]:
        assert np.array_equal(y,d["true_class_index"].to_numpy(int))
        assert base == d["canonical_path"].astype(str).tolist()

    cls=[np.where(y==c)[0] for c in range(C)]
    den=[len(x) for x in cls]
    if any(n==0 for n in den): raise RuntimeError("A class is absent.")
    L=1
    for n in den: L=math.lcm(L,n)
    w=np.array([L//n for n in den],dtype=np.int64)

    contribution=np.zeros(len(y),dtype=np.int64)
    for d in frames:
        src=d[src_col].to_numpy(int); tgt=d[tgt_col].to_numpy(int)
        contribution += ((tgt==y).astype(np.int64)-(src==y).astype(np.int64))*w[y]

    obs_int=int(contribution.sum())
    scale=len(frames)*C*L
    rng=np.random.default_rng(rng_seed)
    b=0; ties=0
    for _ in range(reps):
        # Consume the same class-stratified bootstrap draws as the original
        # combined bootstrap/permutation routine, preserving permutation masks.
        for idx in cls:
            rng.choice(idx,size=len(idx),replace=True)
        swap=rng.random(len(y)) < 0.5
        perm_int=int(np.dot(contribution,np.where(swap,-1,1)))
        b += abs(perm_int) >= abs(obs_int)
        ties += abs(perm_int) == abs(obs_int)

    return {
        "delta":obs_int/scale, "integer_numerator":obs_int,
        "integer_denominator":scale, "extreme_draws_b":int(b),
        "boundary_ties":int(ties), "p_raw":(1+b)/(reps+1),
        "reps":int(reps)
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--reporting-root", required=True,
                    help="release root containing frozen_predictions/")
    ap.add_argument("--reps",type=int,default=10000)
    ap.add_argument("--out",default="IJIES_R1_3_exact_UAR.csv")
    a=ap.parse_args()
    root=Path(a.reporting_root)
    rows=[]
    for stage in ["A","B"]:
        stage_rows=[]
        for t in TARGETS:
            if stage=="A":
                frames=load_stage_a(root,t)
                seed=550001+sum(map(ord,t))
                r=exact_uar(frames,"source_pred","within_pred",seed,a.reps)
            else:
                frames=load_stage_b(root,t)
                seed=stable_int_seed("v35-inference",t,"uar",a.reps)
                r=exact_uar(frames,"source_pred","target_pred",seed,a.reps)
            r.update(stage=stage,target=t,metric="UAR",rng_seed=seed)
            stage_rows.append(r)
        adj=holm([r["p_raw"] for r in stage_rows])
        for r,padj in zip(stage_rows,adj):
            r["p_holm"]=float(padj)
            r["significant_holm_0p05"]=bool(padj<0.05)
            rows.append(r)
    pd.DataFrame(rows).to_csv(a.out,index=False)
    print(pd.DataFrame(rows).to_string(index=False))

if __name__=="__main__":
    main()
