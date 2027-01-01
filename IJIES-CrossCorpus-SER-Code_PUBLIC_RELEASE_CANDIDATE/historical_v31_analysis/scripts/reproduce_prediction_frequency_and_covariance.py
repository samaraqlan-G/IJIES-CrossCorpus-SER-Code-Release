#!/usr/bin/env python3
"""IJIES Paper 2 R1.6 — independent prediction-frequency, confusion, and variance/covariance audit.
Reads only frozen Stage A/B paired-prediction CSVs. No training or prediction changes.
"""
from pathlib import Path
import argparse, csv, json, hashlib, math
from collections import Counter
import numpy as np

CLASSES=['Angry','Sad','Neutral','Happy','Disgust','Fear']
TARGETS=['maleo','ravdess','cremad','emodb']
SEEDS=[42,52,62]
SUBSETS=[1001,1002,1003]

def sha256(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
 return h.hexdigest()

def read_csv(p):
 with open(p,encoding='utf-8',newline='') as f:return list(csv.DictReader(f))

def write_csv(p,rows,cols):
 with open(p,'w',encoding='utf-8',newline='') as f:
  w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)

def uar(y,p):
 out=[]
 for c in range(6):
  idx=(y==c); assert idx.any();out.append(float((p[idx]==c).mean()))
 return float(np.mean(out))

def audit(input_dir,output_dir):
 output_dir.mkdir(parents=True,exist_ok=True)
 runs=[]; freq=[]; confusion=[]; by_target={}; manifest=[]
 for target in TARGETS:
  target_inputs=[]; ref=None
  for stage in 'AB':
   ids=[(None,s) for s in SEEDS] if stage=='A' else [(ss,s) for ss in SUBSETS for s in SEEDS]
   for subset,seed in ids:
    p=input_dir/f'{stage}_{target}_{seed}.csv' if stage=='A' else input_dir/f'{stage}_{target}_{subset}_{seed}.csv'
    if not p.exists():raise FileNotFoundError(f'Missing frozen predictions: {p}')
    rows=read_csv(p)
    y=np.array([int(r['true_class_index']) for r in rows]); assert len(y)==len(set(r['canonical_path'] for r in rows))
    paths=[r['canonical_path'] for r in rows]; assert set(y)==set(range(6))
    if ref is None:ref=(paths,y)
    else:
     assert paths==ref[0] and np.array_equal(y,ref[1]),f'Test rows differ: {p}'
    a=np.array([int(r['source_pred']) for r in rows]);
    b=np.array([int(r['within_pred'] if stage=='A' else r['target_pred']) for r in rows]);
    meta=dict(stage=stage,target=target,subset_seed=('none' if subset is None else subset),model_seed=seed,n_test=len(y))
    au=uar(y,a);bu=uar(y,b)
    runs.append(dict(**meta,source_uar=au,in_domain_uar=bu,delta_uar=bu-au,source_correct=int((a==y).sum()),in_domain_correct=int((b==y).sum())))
    for arm,pred in [('source',a),('in_domain',b)]:
     pred_counts=np.bincount(pred,minlength=6);true_counts=np.bincount(y,minlength=6);assert pred_counts.sum()==len(y)
     probs=pred_counts/len(y);entropy=float(-(probs[probs>0]*np.log2(probs[probs>0])).sum());hhi=float((probs**2).sum())
     key=dict(**meta,arm=arm,uar=au if arm=='source' else bu,pred_mode=CLASSES[int(np.argmax(pred_counts))],pred_mode_count=int(max(pred_counts)),pred_mode_share=float(max(probs)),entropy_bits=entropy,HHI=hhi,unique_pred_classes=int((pred_counts>0).sum()),dominance_ge_90pct=bool(max(probs)>=0.90))
     key.update({f'pred_{c.lower()}':int(v) for c,v in zip(CLASSES,pred_counts)})
     key.update({f'true_{c.lower()}':int(v) for c,v in zip(CLASSES,true_counts)})
     freq.append(key)
     for i in range(6):
      for j in range(6):
       cnt=int(((y==i)&(pred==j)).sum())
       confusion.append(dict(**meta,arm=arm,true_class=CLASSES[i],pred_class=CLASSES[j],count=cnt,true_class_support=int(true_counts[i]),row_normalized=cnt/int(true_counts[i])))
    manifest.append(dict(stage=stage,target=target,subset_seed=subset if subset is not None else '',model_seed=seed,path=str(p),sha256=sha256(p),n_test=len(y)))
    target_inputs.append((meta,y,a,b))
  by_target[target]=target_inputs

 # Exact duplicates for reused system Stage B and independence note.
 reuse=[]
 for t,records in by_target.items():
  records=[(m,y,a,b) for m,y,a,b in records if m['stage']=='B']
  reused='source' if t=='cremad' else 'in_domain'
  for seed in SEEDS:
   rr=sorted([(m,a,b) for m,y,a,b in records if m['model_seed']==seed],key=lambda x:x[0]['subset_seed'])
   predictions=[x[1] if reused=='source' else x[2] for x in rr]
   equality=all(np.array_equal(predictions[0],q) for q in predictions[1:])
   reuse.append(dict(target=t,arm_reused=reused,model_seed=seed,identical_across_3_subsets=equality))
   assert equality, f'Unanticipated reuse failure: {t} seed={seed}'

 # Test integrity: confusion rows sum to true-class counts, and frequencies sum to n_test
 for row in freq:assert sum(row[f'pred_{c.lower()}'] for c in CLASSES)==row['n_test']
 for row in runs:
  k=[r for r in freq if all(r[z]==row[z] for z in ['stage','target','subset_seed','model_seed'])]
  assert len(k)==2
  assert abs(row['source_uar']-next(x['uar'] for x in k if x['arm']=='source'))<1e-12

 # Covariance identities var(D)=var(T)+var(S)-2 cov(S,T)
 cov=[]
 for target in TARGETS:
  for stage in 'AB':
   rs=[r for r in runs if r['stage']==stage and r['target']==target]
   if stage=='A':
    strata=[('model_seeds_3',rs)]
   else:
    strata=[('all_9_run_pairs_descriptive',rs)]
    means=[]
    for seed in SEEDS:
     a=[r for r in rs if r['model_seed']==seed]; means.append(dict(source_uar=np.mean([r['source_uar'] for r in a]),in_domain_uar=np.mean([r['in_domain_uar'] for r in a]),delta_uar=np.mean([r['delta_uar'] for r in a])))
    strata.append(('model_seed_marginal_3',means))
    means2=[]
    for sub in SUBSETS:
     a=[r for r in rs if r['subset_seed']==sub]; means2.append(dict(source_uar=np.mean([r['source_uar'] for r in a]),in_domain_uar=np.mean([r['in_domain_uar'] for r in a]),delta_uar=np.mean([r['delta_uar'] for r in a])))
    strata.append(('subset_marginal_3',means2))
    for sub in SUBSETS:
     strata.append((f'within_subset_{sub}_3_seeds',[r for r in rs if r['subset_seed']==sub]))
   for level,records in strata:
    s=np.array([r['source_uar'] for r in records]);t=np.array([r['in_domain_uar'] for r in records]);d=t-s
    var_s=float(np.var(s,ddof=1));var_t=float(np.var(t,ddof=1));cov_st=float(np.cov(s,t,ddof=1)[0,1]);var_d=float(np.var(d,ddof=1)); check=var_s+var_t-2*cov_st
    assert abs(check-var_d)<1e-12,(target,stage,level,var_d,check)
    cov.append(dict(stage=stage,target=target,analysis_level=level,n_run_pairs=len(records),source_uar_mean=float(s.mean()),in_domain_uar_mean=float(t.mean()),delta_uar_mean=float(d.mean()),source_uar_sample_variance=var_s,source_uar_sd=math.sqrt(var_s),in_domain_uar_sample_variance=var_t,in_domain_uar_sd=math.sqrt(var_t),source_in_domain_sample_covariance=cov_st,paired_delta_sample_variance=var_d,paired_delta_sd=math.sqrt(var_d),identity_var_s_plus_t_minus_2cov=check,source_uar_min=float(s.min()),source_uar_max=float(s.max()),in_domain_uar_min=float(t.min()),in_domain_uar_max=float(t.max())))

 # Class distributions aggregated over fixed observations/runs as mean proportions; not independent observations
 agg=[]
 for target in TARGETS:
  for stage in 'AB':
   for arm in ['source','in_domain']:
    rr=[r for r in freq if r['stage']==stage and r['target']==target and r['arm']==arm]
    for cl in CLASSES:
     shares=np.array([r[f'pred_{cl.lower()}']/r['n_test'] for r in rr]);
     agg.append(dict(stage=stage,target=target,arm=arm,pred_class=cl,mean_prediction_share=float(shares.mean()),sd_across_runs=float(shares.std(ddof=1)),n_run_pairs=len(rr)))
 # high domination results
 dom=[r for r in freq if r['dominance_ge_90pct']]

 def cols(rows):return list(rows[0].keys())
 for name,r in [('run_level_scores',runs),('run_level_predicted_labels',freq),('run_level_confusions',confusion),('variance_covariance',cov),('predicted_label_mean_shares',agg),('reuse_identity',reuse),('input_sha256_manifest',manifest),('dominant_runs_ge90pct',dom)]:
  if r:write_csv(output_dir/f'IJIES_R1_6_{name}.csv',r,cols(r))
 summary={'run_counts':{'stage_a':sum(r['stage']=='A' for r in runs),'stage_b':sum(r['stage']=='B' for r in runs)},'n_prediction_files':len(manifest),'class_order':CLASSES,'dominant_90pct_run_count':len(dom),'dominant_runs':[{k:r[k] for k in ['stage','target','subset_seed','model_seed','arm','pred_mode','pred_mode_count','n_test','pred_mode_share','uar']} for r in dom],'covariance_rows':len(cov),'no_retraining':True,'notes':['Each run is evaluated on the same target test set; run-level proportions must not be treated as independent utterances.','All Stage B 9-cell covariance statistics are descriptive; independent training-run factor count is only 3 model seeds and 3 subset seeds.','Variance of paired gap includes covariance of the two arms; source-only variance alone cannot explain stability.']}
 (output_dir/'IJIES_R1_6_audit_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
 print(json.dumps(summary,indent=2)[:11000]);print('COVARIANCE_SUMMARY')
 for x in cov:
  if x['analysis_level'] in ('model_seeds_3','model_seed_marginal_3','all_9_run_pairs_descriptive'):
   print(x['stage'],x['target'],x['analysis_level'],'means',round(x['source_uar_mean'],4),round(x['in_domain_uar_mean'],4),'SD',round(x['source_uar_sd'],4),round(x['in_domain_uar_sd'],4),'cov',round(x['source_in_domain_sample_covariance'],6),'ΔSD',round(x['paired_delta_sd'],4))
 return runs,freq,confusion,cov,agg,summary

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--input-dir',default='frozen_predictions');a.add_argument('--output-dir',default='recomputed');args=a.parse_args(); audit(Path(args.input_dir),Path(args.output_dir))
