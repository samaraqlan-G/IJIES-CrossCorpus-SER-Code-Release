#!/usr/bin/env python3
"""R2.4-B immutable cohort plan from v3.2 parents + original v3.5.3 subset manifests.
Analysis-only (no model weights/audio). Never publish generated private plan.
"""
import argparse, csv, json, hashlib
from pathlib import Path
from collections import Counter

TARGETS = ('maleo','ravdess','cremad','emodb')
SEEDS = (42,52,62)
SUBSETS = (1001,1002,1003)
CLASS_NAMES = ('Angry','Sad','Neutral','Happy','Disgust','Fear')
TEST_SIZES = {'maleo':90,'ravdess':176,'cremad':1136,'emodb':69}
EMO_CLASS = {e:i for i,e in enumerate(CLASS_NAMES)}


def load_csv(path):
    with open(path,newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def ident(x):
    return (x['dataset'],x['sha256'],int(x['class_index']))


def row_to_item(x,files):
    k=f"{x['dataset']}::{x['sha256']}"
    if k not in files:
        files[k]={
            'dataset':x['dataset'],'sha256':x['sha256'],
            'canonical_sha256':x.get('canonical_sha256') or '',
            'canonical_path':x['canonical_path'],
            'label':int(x['class_index']),
            'emotion':x['thesis_emotion'],
            'split_origin':x.get('split','')
        }
    else:
        old=files[k]
        assert int(x['class_index'])==old['label'] and x['canonical_path']==old['canonical_path'],(k,'label/path conflict')
    assert x['thesis_emotion']==CLASS_NAMES[int(x['class_index'])],(k,'bad label mapping')
    return k


def class_vector(xs):
    cnt=Counter(int(x['class_index']) for x in xs)
    return [cnt[i] for i in range(6)]


def same_id_set(a,b):
    return {ident(r) for r in a} == {ident(r) for r in b}


def build(root):
    files={}; models={}; pairs=[]; audit=[]; cohort={}
    parents={t:load_csv(root/'manifests'/f'parent_{t}.csv') for t in TARGETS}
    stage_b={(t,sub):load_csv(root/'manifests'/f'stageb_{t}_{sub}.csv') for t in TARGETS for sub in SUBSETS}
    full_source=[r for r in stage_b[('cremad',1001)] if r['v35_domain_role']=='source']
    full_source_by_part={part:[r for r in full_source if r['v35_partition']==part] for part in ('train','validation')}
    assert len(full_source_by_part['train'])==2095 and len(full_source_by_part['validation'])==424
    for part in ('train','validation'):
        assert all(r['dataset']=='eseravd' for r in full_source_by_part[part])
        assert len({ident(r) for r in full_source_by_part[part]})==len(full_source_by_part[part])
    assert not set(map(ident,full_source_by_part['train'])) & set(map(ident,full_source_by_part['validation']))
    cohort['source_full']={p:[row_to_item(x,files) for x in full_source_by_part[p]] for p in ('train','validation')}

    for t in TARGETS:
        parent=parents[t]
        assert set(r['dataset'] for r in parent)=={t}
        parts={p:[r for r in parent if r['split']==p] for p in ('train','validation','test')}
        assert len(parts['test'])==TEST_SIZES[t]
        assert len(set(map(ident,parent)))==len(parent)
        assert not any(set(map(ident,parts[a])) & set(map(ident,parts[b])) for a,b in [('train','validation'),('train','test'),('validation','test')])
        cohort[f'{t}_parent']={p:[row_to_item(x,files) for x in parts[p]] for p in ('train','validation','test')}
        audit.append({'target':t,'stage':'A','subset':'full','source_train':class_vector(full_source_by_part['train']),
                      'source_validation':class_vector(full_source_by_part['validation']),
                      'target_train':class_vector(parts['train']),'target_validation':class_vector(parts['validation']),
                      'target_test':class_vector(parts['test']),'test_membership_same':True})
        for s in SUBSETS:
            rows=stage_b[(t,s)]; tmp={}
            for role in ('source','target'):
                tmp[role]={p:[r for r in rows if r['v35_domain_role']==role and r['v35_partition']==p]
                           for p in ('train','validation','test')}
            assert same_id_set(tmp['target']['test'],parts['test']),('test mismatch',t,s)
            assert len(tmp['source']['test'])==0
            for p in ('train','validation'):
                assert class_vector(tmp['source'][p])==class_vector(tmp['target'][p]),('class size mismatch',t,s,p)
            assert not set(map(ident,tmp['target']['test'])) & set(map(ident,tmp['target']['train']+tmp['target']['validation']))
            for p in ('train','validation'):
                assert {ident(x) for x in tmp['source'][p]}.issubset(set(map(ident,full_source_by_part[p])))
                assert {ident(x) for x in tmp['target'][p]}.issubset(set(map(ident,parts[p])))
                if t=='cremad': assert same_id_set(tmp['source'][p],full_source_by_part[p])
                else: assert same_id_set(tmp['target'][p],parts[p])
            cohort[f'{t}_B{s}']={role:{p:[row_to_item(x,files) for x in tmp[role][p]]
                   for p in ('train','validation','test') if role!='source' or p!='test'} for role in ('source','target')}
            audit.append({'target':t,'stage':'B','subset':s,
                          'source_train':class_vector(tmp['source']['train']),
                          'source_validation':class_vector(tmp['source']['validation']),
                          'target_train':class_vector(tmp['target']['train']),
                          'target_validation':class_vector(tmp['target']['validation']),
                          'target_test':class_vector(tmp['target']['test']),
                          'test_membership_same':True})

    def add_model(key,train,val,parent_id,seed):
        if key in models:
            assert models[key]['train']==train and models[key]['validation']==val
            return
        assert train and val
        a=set(train);b=set(val)
        assert not a&b,(key,'train/val overlap')
        assert all(files[f]['label'] in range(6) for f in train+val)
        models[key]={'train':train,'validation':val,'parent_cohort':parent_id,'seed':seed,
                     'train_counts':[Counter(files[f]['label'] for f in train)[i] for i in range(6)],
                     'validation_counts':[Counter(files[f]['label'] for f in val)[i] for i in range(6)]}

    for seed in SEEDS:
        add_model(f'A_SOURCE_eseravd_s{seed}',cohort['source_full']['train'],cohort['source_full']['validation'],'source_full',seed)
    for t in TARGETS:
        par=cohort[f'{t}_parent']
        for seed in SEEDS:
            full_source_key=f'A_SOURCE_eseravd_s{seed}'
            full_target_key=f'A_TARGET_{t}_s{seed}'
            add_model(full_target_key,par['train'],par['validation'],f'{t}_parent',seed)
            pairs.append({'stage':'A','target':t,'subset_seed':'full','model_seed':seed,
                          'source_model':full_source_key,'target_model':full_target_key,'test':par['test']})
            for sub in SUBSETS:
                b=cohort[f'{t}_B{sub}']
                if t=='cremad':
                    s_key=full_source_key
                    t_key=f'B_TARGET_{t}_sub{sub}_s{seed}'
                    add_model(t_key,b['target']['train'],b['target']['validation'],f'{t}_B{sub}_target',seed)
                else:
                    s_key=f'B_SOURCE_{t}_sub{sub}_s{seed}'
                    add_model(s_key,b['source']['train'],b['source']['validation'],f'{t}_B{sub}_source',seed)
                    t_key=full_target_key
                pairs.append({'stage':'B','target':t,'subset_seed':sub,'model_seed':seed,
                              'source_model':s_key,'target_model':t_key,'test':par['test']})
    assert len(models)==51,(len(models),'expected 51 independent head fits')
    assert len(pairs)==48,(len(pairs),'expected 48 paired model evaluations')
    for x in pairs:
        assert not set(x['test']) & (set(models[x['source_model']]['train'])|
                                         set(models[x['source_model']]['validation'])|
                                         set(models[x['target_model']]['train'])|
                                         set(models[x['target_model']]['validation']))
    return {'schema':'R2.4B-v1.0','classes':CLASS_NAMES,'files':files,'models':models,'pairs':pairs,'audit':audit}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--package-root',default=str(Path(__file__).parent));p.add_argument('--out',default='')
    a=p.parse_args(); root=Path(a.package_root)
    plan=build(root)
    out=Path(a.out) if a.out else root/'run_plan_PRIVATE.json'
    out.write_text(json.dumps(plan,indent=2),encoding='utf8')
    report={'file_count':len(plan['files']),'unique_model_fits':len(plan['models']),
            'paired_test_runs':len(plan['pairs']),'stageA_runs':sum(x['stage']=='A' for x in plan['pairs']),
            'stageB_runs':sum(x['stage']=='B' for x in plan['pairs']),
            'target_sizes':{t:len(next(p['test'] for p in plan['pairs'] if p['target']==t)) for t in TARGETS},
            'audit_count':len(plan['audit']),'no_split_test_overlap':True}
    (root/'PREFLIGHT_QA.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    with (root/'PREFLIGHT_COUNTS.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(plan['audit'][0])); w.writeheader()
        for r in plan['audit']:w.writerow({k:json.dumps(v) if isinstance(v,list) else v for k,v in r.items()})
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
