#!/usr/bin/env python3
"""R1.5 speaker-level uncertainty audit: frozen paired predictions only; no training.

Fully deterministic. Uses independent RNG streams per target-stage;
compares speaker-only and speaker+run-factor uncertainty under identical speaker draws.
"""
from pathlib import Path
import argparse
from itertools import product
from math import lcm
import hashlib, json
import numpy as np
import pandas as pd

ROOT=Path.cwd()
BASE=ROOT/'frozen_predictions'
CORPORA=('ravdess','cremad','emodb')
STAGES=('A','B')
LABELS=('Angry','Sad','Neutral','Happy','Disgust','Fear')
REPS=10000
SEED=20261222

def speaker_id(path,corpus):
    name=Path(path).name
    if corpus=='cremad': return name.split('_')[0]
    if corpus=='ravdess': return name.rsplit('.',1)[0].split('-')[-1]
    if corpus=='emodb': return name[:2]
    raise ValueError(corpus)

def read_runs(corpus,stage):
    files=sorted(BASE.glob(f'{stage}_{corpus}_*.csv'))
    assert len(files)==(3 if stage=='A' else 9),(corpus,stage,len(files))
    # Sort by seed and subset explicitly to define stable crossed grid
    if stage=='A':
        files=sorted(files,key=lambda x:int(x.stem.rsplit('_',1)[-1]))
    else:
        files=sorted(files,key=lambda x:(int(x.stem.split('_')[-2]),int(x.stem.split('_')[-1])))
    frames=[pd.read_csv(f) for f in files]
    cols=frames[0].columns
    tcol='within_pred' if stage=='A' else 'target_pred'
    for col in ['canonical_path','true_class_index','source_pred',tcol]:
        assert col in cols, (corpus,stage,col)
    ids=frames[0]['canonical_path'].astype(str).tolist()
    y=frames[0]['true_class_index'].to_numpy(int)
    for f in frames[1:]:
        assert f['canonical_path'].astype(str).tolist()==ids,(corpus,stage,'paths differ')
        assert np.array_equal(f['true_class_index'].to_numpy(int),y),(corpus,stage,'true labels differ')
    sp=np.array(frames[0]['speaker_cluster_id'].astype(str).tolist() if 'speaker_cluster_id' in frames[0].columns else [speaker_id(p,corpus) for p in ids],dtype=str)
    unique=sorted(set(sp))
    n_sp=len(unique)
    n_classes=6
    support=np.zeros((n_sp,n_classes),np.int64)
    diff=np.zeros((len(files),n_sp,n_classes),np.int64)
    # per-utterance correctness difference for utterance resampling
    full_diff=np.zeros((len(files),len(y)),np.int64)
    for r,f in enumerate(frames):
        src=f.source_pred.to_numpy(int)
        tgt=f[tcol].to_numpy(int)
        full_diff[r]=(tgt==y).astype(np.int64)-(src==y).astype(np.int64)
    for g,ident in enumerate(unique):
        for c in range(n_classes):
            ix=np.flatnonzero((sp==ident)&(y==c))
            support[g,c]=len(ix)
            if len(ix): diff[:,g,c]=full_diff[:,ix].sum(axis=1)
    original=support.sum(axis=0)
    assert np.all(original>0),(corpus,stage,'missing class in full test')
    obs=(diff.sum(axis=1)/original).mean(axis=0).mean()
    return dict(corpus=corpus,stage=stage,files=files,speakers=unique,support=support,diff=diff,y=y,full_diff=full_diff,
                obs=obs,original=original)

def exact_signflip(d):
    sup=d['support'];diff=d['diff'];G=len(d['speakers']);den=sup.sum(axis=0)
    L=lcm(*den.tolist()); weights=(L//den).astype(np.int64)
    # Integer per-speaker contributions, averaged across run pairs and classes (scale omitted for test)
    per_speaker=(diff*weights[None,None,:]).sum(axis=(0,2))
    obs=int(per_speaker.sum())
    assert obs != 0
    vals=np.empty(1<<G,dtype=np.int64)
    for j in range(1<<G):
        signs=np.array([1 if j&(1<<g) else -1 for g in range(G)],np.int64)
        vals[j]=int(signs@per_speaker)
    b=int(np.sum(np.abs(vals)>=abs(obs)))
    p=b/len(vals)
    return dict(extreme=b,total=len(vals),p=p,observed_stat_integer=obs,integer_common_denominator=int(L),
                per_speaker_integer_contribution=per_speaker.tolist())

def holm(p):
    p=np.asarray(p,float);n=len(p);order=np.argsort(p); out=np.zeros(n)
    running=0.
    for k,i in enumerate(order):
        running=max(running,(n-k)*p[i]);out[i]=min(1.,running)
    return out

def speaker_estimates(d):
    sup=d['support'];dif=d['diff'];res=[]
    for g,sp in enumerate(d['speakers']):
        present=sup[g]>0
        # Speaker UAR includes only classes observed for that speaker, not absent classes with recall=0.
        local=(dif[:,g,present]/sup[g,present]).mean()
        # LOO UAR recomputes pooled denominator n_c from remaining speakers
        remaining_sup=sup.sum(axis=0)-sup[g]
        if np.any(remaining_sup==0):
            loo=np.nan
        else:
            loo=( (dif.sum(axis=1)-dif[:,g,:]) / remaining_sup ).mean()
        res.append(dict(stage=d['stage'],target=d['corpus'].upper(),speaker_code=sp,
                        n_utterances=int(sup[g].sum()),n_emotions_present=int(present.sum()),
                        source_target_delta_UAR_within_speaker=float(local),
                        delta_UAR_leave_one_speaker_out=float(loo),
                        **{f'support_{lab}':int(sup[g,c]) for c,lab in enumerate(LABELS)}))
    return res

def score_from_counts(speaker_mult, d, run_idx=None):
    sup=(speaker_mult @ d['support']).astype(float)
    if np.any(sup==0):return float('nan')
    numerator=np.einsum('g,rgc->rc',speaker_mult,d['diff'],optimize=True)
    if run_idx is None: return float((numerator/sup).mean())
    return float((numerator[run_idx,:]/sup).mean())

def cluster_bootstrap(d,reps,seed):
    G=len(d['speakers']);R=len(d['files']); rng=np.random.default_rng(seed)
    # SAME speaker draws for both analyses, isolating run resampling as the only changed factor.
    baseline=[];expanded=[];counts_missing=0;draw_hash=hashlib.sha256()
    for i in range(reps):
        draw=rng.integers(0,G,size=G)
        counts=np.bincount(draw,minlength=G)
        draw_hash.update(counts.astype(np.int16).tobytes())
        conditional=score_from_counts(counts,d)
        if np.isnan(conditional):
            counts_missing+=1
            continue
        if d['stage']=='A':
            runs=rng.integers(0,3,size=3)
        else:
            # independently resample the 3 observed subset IDs and 3 observed model seed IDs;
            # reconstruct all 3x3 crossed cells (subset-major index = 3*subset+seed).
            subsets=rng.integers(0,3,size=3)
            seeds=rng.integers(0,3,size=3)
            runs=np.array([3*s+t for s in subsets for t in seeds],dtype=int)
        additional=score_from_counts(counts,d,run_idx=runs)
        baseline.append(conditional); expanded.append(additional)
    a=np.asarray(baseline);b=np.asarray(expanded)
    assert len(a)==reps,(len(a),counts_missing)
    return dict(stage=d['stage'],target=d['corpus'].upper(),n_speakers=G,n_runs=R,reps=reps,
                observed=d['obs'],speaker_only_low=float(np.quantile(a,.025)),speaker_only_high=float(np.quantile(a,.975)),
                speaker_and_run_low=float(np.quantile(b,.025)),speaker_and_run_high=float(np.quantile(b,.975)),
                speaker_only_sd=float(a.std(ddof=1)),speaker_and_run_sd=float(b.std(ddof=1)),
                invalid_speaker_draws=counts_missing,matched_speaker_draws_sha256=draw_hash.hexdigest(),
                speaker_only_pr_positive=float((a>0).mean()),speaker_run_pr_positive=float((b>0).mean()))

def utterance_bootstrap_fixed(d,reps,seed):
    rng=np.random.default_rng(seed)
    y=d['y'];D=d['full_diff'].mean(axis=0)
    classes=[np.flatnonzero(y==c) for c in range(6)]
    # Resample utterances per class; fixed run-pair weights, no speaker clustering
    scores=np.empty(reps,float)
    for j in range(reps):
        scores[j]=np.mean([D[rng.choice(ix,size=len(ix),replace=True)].mean() for ix in classes])
    return dict(low=float(np.quantile(scores,.025)),high=float(np.quantile(scores,.975)),sd=float(scores.std(ddof=1)))

def main():
    global ROOT, BASE, REPS, SEED
    parser=argparse.ArgumentParser(description="R1.5 paired speaker-level audit; no model training")
    parser.add_argument("--input-root", default="frozen_predictions", help="Folder with A_<target>_<seed>.csv and B_<target>_<subset>_<seed>.csv")
    parser.add_argument("--output-dir", default="recomputed")
    parser.add_argument("--reps", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261222)
    args=parser.parse_args()
    BASE=Path(args.input_root)
    ROOT=Path(args.output_dir)
    ROOT.mkdir(parents=True,exist_ok=True)
    REPS=args.reps
    SEED=args.seed
    outcomes=[];sp_details=[];boots=[];all_stats={}
    for stage in STAGES:
        for corp in CORPORA:
            d=read_runs(corp,stage)
            sp_details.extend(speaker_estimates(d))
            perm=exact_signflip(d)
            pair=cluster_bootstrap(d,REPS,seed=SEED+sum(ord(c) for c in corp)+(0 if stage=='A' else 100000))
            ub=utterance_bootstrap_fixed(d,REPS,seed=SEED+500000+sum(ord(c) for c in corp)+(0 if stage=='A' else 100000))
            outcomes.append(dict(stage=stage,target=corp.upper(),n_utterances=len(d['y']),speakers=len(d['speakers']),
                                 runs=len(d['files']),delta_uar=d['obs'],exact_p=perm['p'],
                                 exact_extreme=perm['extreme'],exact_patterns=perm['total'],
                                 min_two_sided_p=2/perm['total'],
                                 class_support='/'.join(map(str,d['original'])),
                                 speaker_delta_min=min(x['source_target_delta_UAR_within_speaker'] for x in sp_details if x['stage']==stage and x['target']==corp.upper()),
                                 speaker_delta_max=max(x['source_target_delta_UAR_within_speaker'] for x in sp_details if x['stage']==stage and x['target']==corp.upper()),
                                 loo_min=min(x['delta_UAR_leave_one_speaker_out'] for x in sp_details if x['stage']==stage and x['target']==corp.upper()),
                                 loo_max=max(x['delta_UAR_leave_one_speaker_out'] for x in sp_details if x['stage']==stage and x['target']==corp.upper()),
                                 absent_speaker_class_cells=int(np.sum(d['support']==0))))
            boots.append(dict(**pair,utterance_only_low=ub['low'],utterance_only_high=ub['high'],utterance_only_sd=ub['sd']))
            all_stats[f'{stage}_{corp}']=dict(exact_test=perm,bootstrap=pair,support=d['support'].tolist(),speaker_ids=d['speakers'])
    for stage in STAGES:
        ids=[i for i,r in enumerate(outcomes) if r['stage']==stage]
        adj=holm([outcomes[i]['exact_p'] for i in ids])
        for i,p in zip(ids,adj):outcomes[i]['speaker_holm_p']=float(p)
    pd.DataFrame(outcomes).to_csv(ROOT/'IJIES_R1_5_speaker_exact_tests.csv',index=False,float_format='%.12g')
    pd.DataFrame(sp_details).to_csv(ROOT/'IJIES_R1_5_per_speaker_and_LOO.csv',index=False,float_format='%.12g')
    pd.DataFrame(boots).to_csv(ROOT/'IJIES_R1_5_bootstrap_sensitivity.csv',index=False,float_format='%.12g')
    (ROOT/'IJIES_R1_5_audit_metadata.json').write_text(json.dumps(dict(repetitions=REPS,random_seed=SEED,
         rule_absent_class='within-speaker UAR: average recall over labels present for that speaker, never impute 0; pooled resampling: recompute class supports from drawn speakers; if any class absent, reject/invalidate replicate',
         null='joint source/target prediction exchangeability within each speaker (including all correlated utterances and all frozen run conditions)',
         complete_results=all_stats),indent=2),encoding='utf-8')
    print('\nSPEAKER EXACT TESTS');print(pd.DataFrame(outcomes).to_string(index=False))
    print('\nBOOTSTRAP SENSITIVITY');print(pd.DataFrame(boots).to_string(index=False))
if __name__=='__main__':main()
