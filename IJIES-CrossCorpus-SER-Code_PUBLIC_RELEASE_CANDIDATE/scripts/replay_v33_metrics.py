#!/usr/bin/env python3
"""Independent STANDARD-LIBRARY descriptive replay of deidentified new v3.3 predictions.

Runs do not retrain models and do not perform any new test inference.
Fixed tests: UAR/F1 per pair, average stage-level UAR/F1 contrast per target.
Group tests: pooled predictions across five folds per target and seed, then average seed-level gaps.
Statistical significance is NOT calculated here; dependent comparisons must not be
misrepresented as independent replications.
"""
from pathlib import Path
from collections import defaultdict
import csv, json, statistics

ROOT=Path(__file__).resolve().parents[1]
E=ROOT/'evidence_v33'
OUT=ROOT/'derived_outputs'
OUT.mkdir(exist_ok=True)
LABELS=list(range(1,7))

def rows(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def score(records, predkey):
    y=[int(r['label_id']) for r in records]
    p=[int(r[predkey]) for r in records]
    assert len(y)>0 and all(x in LABELS for x in y+p)
    sup={c:sum(t==c for t in y) for c in LABELS}
    assert all(sup[c]>0 for c in LABELS),f'Class missing: {sup}'
    tp={c:sum(t==c and q==c for t,q in zip(y,p)) for c in LABELS}
    pred={c:sum(q==c for q in p) for c in LABELS}
    recall={c:tp[c]/sup[c] for c in LABELS}
    f1={c:(2*tp[c]/(sup[c]+pred[c]) if sup[c]+pred[c] else 0) for c in LABELS}
    return {'uar':sum(recall.values())/6,'macro_f1':sum(f1.values())/6,
            'support':sup,'recall':recall}

def write(name, rs, fields):
    with (OUT/name).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader();w.writerows(rs)

def pair_eval(rr):
    s=score(rr,'source_pred');t=score(rr,'in_domain_pred')
    return {'n':len(rr),'source_uar':s['uar'],'in_domain_uar':t['uar'],
            'gap_uar':t['uar']-s['uar'], 'source_macro_f1':s['macro_f1'],
            'in_domain_macro_f1':t['macro_f1'],
            'gap_macro_f1':t['macro_f1']-s['macro_f1']}

fixed_files=sorted((E/'fixed_tests').glob('pair_*.csv'))
assert len(fixed_files)==80,f'Expected 80, found {len(fixed_files)}'
fixed=[];membership={};keys=set()
for f in fixed_files:
    rr=rows(f)
    r=rr[0];target=r['target']; stage=r['stage'];seed=int(r['seed']);sub=r['subset']
    assert all((x['target'],x['stage'],x['seed'],x['subset'])==(target,stage,str(seed),sub) for x in rr)
    ids={(x['clip_id'],x['label_id']) for x in rr}
    assert len(ids)==len(rr)
    if target in membership:assert ids==membership[target],f'Changed fixed test IDs: {target}'
    else: membership[target]=ids
    key=(target,stage,seed,sub)
    assert key not in keys,key
    keys.add(key)
    fixed.append({'target':target,'stage':stage,'seed':seed,'subset':sub,**pair_eval(rr)})
assert len(keys)==80
write('fixed_test_80_pair_metrics.csv',fixed,list(fixed[0]))
summary=[]
for target in sorted({r['target'] for r in fixed}):
    for stage in ['A','B']:
        rr=[r for r in fixed if r['target']==target and r['stage']==stage]
        assert len(rr)==(5 if stage=='A' else 15)
        summary.append({'target':target,'stage':stage,'n_dependent_pairs':len(rr),
                        **{'mean_'+k:statistics.mean(r[k] for r in rr)
                            for k in ['source_uar','in_domain_uar','gap_uar','source_macro_f1','in_domain_macro_f1','gap_macro_f1']}})
write('fixed_test_stage_summary.csv',summary,list(summary[0]))

fold_files=sorted((E/'speaker_folds').glob('group_*.csv'))
assert len(fold_files)==30,f'Expected 30, found {len(fold_files)}'
foldmetrics=[];byseed=defaultdict(list);fold_speaker=defaultdict(dict)
for f in fold_files:
    rr=rows(f);r=rr[0];target=r['target'];seed=int(r['seed']);fold=int(r['fold'])
    assert all((x['target'],int(x['seed']),int(x['fold']))==(target,seed,fold) for x in rr)
    assert len({x['clip_id'] for x in rr})==len(rr)
    byseed[(target,seed)].extend(rr)
    sp={x['speaker_cluster_id'] for x in rr}; assert '' not in sp, 'Missing speaker in heldout corpus'
    if (target,seed) not in fold_speaker:fold_speaker[(target,seed)]={}
    fold_speaker[(target,seed)][fold]=sp
    foldmetrics.append({'target':target,'seed':seed,'fold':fold,**pair_eval(rr)})
write('speaker_fold_30_run_metrics.csv',foldmetrics,list(foldmetrics[0]))
seedmetrics=[]
for (target,seed),rr in sorted(byseed.items()):
    assert len(fold_speaker[(target,seed)])==5
    vals=list(fold_speaker[(target,seed)].values())
    assert all(vals[i].isdisjoint(vals[j]) for i in range(5) for j in range(i+1,5)),f'Speaker fold overlap: {target}, seed {seed}'
    assert len({x['clip_id'] for x in rr})==len(rr),f'Clip fold overlap: {target}, seed {seed}'
    seedmetrics.append({'target':target,'seed':seed,**pair_eval(rr)})
assert len(seedmetrics)==6
write('speaker_fold_6_pooled_seed_metrics.csv',seedmetrics,list(seedmetrics[0]))
summary2=[]
for tar in sorted({r['target'] for r in seedmetrics}):
    ss=[r for r in seedmetrics if r['target']==tar]
    assert len(ss)==3
    summary2.append({'target':tar,'seeds':3,'speaker_folds_per_seed':5,
                     **{'mean_'+k:statistics.mean(r[k] for r in ss)
                         for k in ['source_uar','in_domain_uar','gap_uar','source_macro_f1','in_domain_macro_f1','gap_macro_f1']}})
write('speaker_fold_summary.csv',summary2,list(summary2[0]))
print('PASS: 80 fixed-test paired files; 30 held-out group files; unchanged target IDs; distinct fold speakers.')
for r in summary:print('FIXED',r['target'],r['stage'],'gapUAR=',round(r['mean_gap_uar'],5))
for r in summary2:print('GROUP',r['target'],'gapUAR=',round(r['mean_gap_uar'],5))
print('Descriptive summaries in',OUT)
