#!/usr/bin/env python3
"""IJIES R2.3 Route B — ISOLATED E3 v3.3 five-seed research campaign.

GUARDS
* Original source v3.1 not assumed equivalent to v3.3; this is a NEW SAME-CODE series.
* Frozen original datasets/splits are read-only and historic model folders untouched.
* Train commands cannot load/evaluate original or speaker-fold test utterances.
* No test prediction generation until all 85 training completions pass an integrity gate.
* One-shot evaluation requires an explicit command-line unlock phrase.
* Strict manifests, unchanged target tests, no label smoothing, per-training-split normalization.
* 'postcheck' only reads completed outputs and never trains or evaluates.

Non-TF commands 'package-check', 'preflight', 'audit-train' use Python stdlib + pandas.
Scientific model fitting requires TensorFlow/librosa/soundfile/sklearn in Colab.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib.util, json, os, sys, uuid, gc
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

LABELS=[1,2,3,4,5,6]
TARGETS=['MALEO','RAVDESS','CREMA-D','EMO-DB']
SUBSETS=[1001,1002,1003]
SEEDS=[42,52,62,72,82]
FIT_COUNT=85
EVAL_COUNT=80
GROUP_FIT_COUNT=30
GROUP_EVAL_COUNT=30
GROUP_CAMPAIGN='IJIES_R23_GROUP_V33_SPEAKER_HELDOUT_3SEEDS'
SOURCE_SPLIT_SHA='954291995f1c73e8a86f91007d207facbf59b2095c51cae26a7102db2561d536'
UNLOCK='I_ACKNOWLEDGE_ONE_SHOT_FROZEN_TEST_EVALUATION'
TRAINING_CAMPAIGN='IJIES_R23_ROUTE_B_V33_ALL5SEEDS_NO_HISTORICAL_POOL'

def sha(path:Path)->str:
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()

def canonical_json(data):
    return json.dumps(data,sort_keys=True,separators=(',',':'),default=str)

def fail(msg): raise RuntimeError(msg)

def load_json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def write_atomic(p,obj):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp.'+uuid.uuid4().hex)
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True,default=str),encoding='utf8')
    os.replace(tmp,p)

def args_csv(p):
    with Path(p).open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))

def package_root(p):
    p=Path(p).resolve()
    assert (p/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py').is_file()
    return p

def verify_package(pkg):
    idx=args_csv(pkg/'SHA256_PACKAGE_MANIFEST.csv')
    assert len(idx)>=25,'Unexpectedly small package inventory'
    for x in idx:
        p=pkg/x['relative_path']
        if not p.is_file() or sha(p)!=x['sha256']:
            fail(f'Package checksum mismatch: {p}')
    fits=args_csv(pkg/'protocol'/'IJIES_R2_3_All_5Seed_85Fit_Schedule.csv')
    pairs=args_csv(pkg/'protocol'/'IJIES_R2_3_All_5Seed_80Evaluation_Schedule.csv')
    assert len(fits)==FIT_COUNT and len(pairs)==EVAL_COUNT
    assert {int(x['seed']) for x in fits}==set(SEEDS)
    names={x['model_id'] for x in fits}
    assert len(names)==FIT_COUNT
    assert all(x['source_model'] in names and x['in_domain_model'] in names for x in pairs)
    assert {x['stage'] for x in pairs}=={'A','B'}
    assert (len(list((pkg/'manifests').glob('*.csv')))==16)
    protocol=load_json(pkg/'protocol'/'ROUTE_B_EXECUTION_LOCK.json')
    assert protocol['branch']=='B_SAME_CODE_FIVE_SEED' and protocol['original_v31_parity_proven'] is False
    assert protocol['approved_seeds']==SEEDS
    assert protocol['fit_count']==FIT_COUNT and protocol['eval_count']==EVAL_COUNT
    assert protocol['source_script_sha256']==sha(pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py')
    print(f'PASS: {len(idx)} SHA-256 checks, {FIT_COUNT} fits, {EVAL_COUNT} evaluation plans, 16 frozen A/B manifests.')
    return fits,pairs,protocol

def clean_dataset(x):
    d={'MALEO':'maleo','RAVDESS':'ravdess','CREMA-D':'cremad','EMO-DB':'emodb','E-SERAVD':'eseravd'}
    return d[str(x)]

def tidy_frame(df):
    df=df.copy()
    df['canonical_path']=df['canonical_path'].astype(str)
    df['label_id']=df['label_id'].astype(int)
    df['class_index']=df['label_id']-1
    assert set(df['label_id'])==set(LABELS)
    assert df['canonical_path'].is_unique
    assert df['class_index'].between(0,5).all()
    return df.reset_index(drop=True)

def read_parent(pkg,target):
    df=pd.read_csv(pkg/'manifests'/f'parent_{clean_dataset(target)}.csv',low_memory=False)
    return df

def read_stageb(pkg,target,subset):
    df=pd.read_csv(pkg/'manifests'/f'stageb_{clean_dataset(target)}_{int(subset)}.csv',low_memory=False)
    return df

def subset_role(df,role,split):
    ans=df.loc[(df['v35_domain_role'].astype(str)==role)&(df['v35_partition'].astype(str)==split)]
    if len(ans)==0:fail(f'Empty subset selection: {role} {split}')
    return tidy_frame(ans)

def partition_parent(df,split):
    return tidy_frame(df[df['split'].astype(str)==split])

def signatures(train,val):
    def lines(fr,partition):
        return sorted(f"{partition}|{r.canonical_path}|{int(r.label_id)}|{getattr(r,'sha256', '')}" for r in fr.itertuples(index=False))
    payload='\n'.join(lines(train,'train')+lines(val,'validation'))
    return hashlib.sha256(payload.encode()).hexdigest()

def get_fit_data(pkg,source,fit):
    role=fit['role'];target=fit['dataset'];subset=fit['subset']
    if role=='source_full':
        return tidy_frame(source['train']),tidy_frame(source['validation'])
    if role=='target_full':
        a=read_parent(pkg,target)
        return partition_parent(a,'train'),partition_parent(a,'validation')
    if role in ('source_matched','target_matched'):
        # For source_matched the fit.dataset is E-SERAVD: the target is encoded in model_id.
        if role=='source_matched':
            matches=[t for t in TARGETS if f'E3_{t}_' in fit['model_id']]
            assert len(matches)==1
            corpus=matches[0]
            dom='source'
        else:
            corpus=target;dom='target'
        a=read_stageb(pkg,corpus,int(subset))
        return subset_role(a,dom,'train'),subset_role(a,dom,'validation')
    fail(f'Unsupported role {role}')

def audit_manifest_set(pkg,source):
    fits,pairs,_=verify_package(pkg)
    # Within each target, the Stage-B test set is IDENTICAL to the original parent test.
    for target in TARGETS:
        parent=read_parent(pkg,target)
        ptest=partition_parent(parent,'test')
        ids=set(ptest['canonical_path'])
        n=len(ids)
        for subset in SUBSETS:
            stage=read_stageb(pkg,target,subset)
            test=subset_role(stage,'target','test')
            assert set(test['canonical_path'])==ids,(target,subset,'test IDs changed')
            labels=ptest.set_index('canonical_path')['label_id']
            assert all(labels[x.canonical_path]==x.label_id for x in test.itertuples(index=False))
            st=subset_role(stage,'source','train')
            sv=subset_role(stage,'source','validation')
            tt=subset_role(stage,'target','train')
            tv=subset_role(stage,'target','validation')
            for lab in LABELS:
                assert (st.label_id==lab).sum()==(tt.label_id==lab).sum(),(target,subset,lab,'train')
                assert (sv.label_id==lab).sum()==(tv.label_id==lab).sum(),(target,subset,lab,'validation')
            assert set(st.canonical_path).isdisjoint(tt.canonical_path)
            assert set(tt.canonical_path).isdisjoint(test.canonical_path)
            assert set(tv.canonical_path).isdisjoint(test.canonical_path)
            assert set(st.canonical_path).isdisjoint(sv.canonical_path)
            assert set(tt.canonical_path).isdisjoint(tv.canonical_path)
        print(f'PASS test identity & Stage-B quotas: {target}, test n={n}, 3 subsets')
    # Fingerprints for same model schedules must be deterministic and all-source included.
    counts={}
    for fit in fits:
        train,val=get_fit_data(pkg,source,fit)
        assert set(train.canonical_path).isdisjoint(val.canonical_path)
        counts[fit['model_id']]={'train':len(train),'validation':len(val),'signature':signatures(train,val)}
    assert len(counts)==FIT_COUNT
    return counts

def source_frames(project):
    split=Path(project)/'SER_EXPERIMENTS_V2'/'splits'/'eseravd_group_disjoint_split_v1.csv'
    assert split.is_file() and sha(split)==SOURCE_SPLIT_SHA, 'Historical E-SERAVD split checksum failed'
    data=pd.read_csv(split,low_memory=False)
    assert set(data['split'])=={'train','validation','test'}
    groups={k:set(data.loc[data.split==k,'source_group_code'].astype(str)) for k in ('train','validation','test')}
    assert not(groups['train']&groups['validation'] or groups['train']&groups['test'] or groups['validation']&groups['test'])
    return {'train':data[data.split=='train'].copy(),'validation':data[data.split=='validation'].copy()}

def verify_folds(pkg,project):
    protocol=load_json(pkg/'speaker_folds'/'GROUP_FOLD_PROTOCOL.json')
    master=pd.read_csv(Path(project)/'DATA_CANONICAL_V2'/'manifests'/'analysis_manifest_final.csv',low_memory=False)
    for d in ['cremad','ravdess']:
        original=master[master.dataset==d]
        for i in range(1,6):
            path=pkg/'speaker_folds'/f'{d}_speaker_fold_{i:02d}.csv'
            assert protocol['fold_manifest_hashes'][path.name]==sha(path)
            frame=pd.read_csv(path,low_memory=False)
            assert set(frame['canonical_path'])==set(original['canonical_path'])
            g={s:set(frame.loc[frame.split==s,'speaker_id'].astype(str)) for s in ['train','validation','test']}
            assert not(g['train']&g['validation'] or g['train']&g['test'] or g['validation']&g['test'])
            assert all(set(frame.loc[frame.split==s,'label_id'].astype(int))==set(LABELS) for s in g)
    print('PASS: all ten speaker held-out fold manifests source-hash verified and speaker-disjoint.')

def shadow_root(project,output):
    # Reuse previously tested pilot method; outputs always outside the original project root.
    source_file=Path(__file__).resolve().parent/'source'/'ijies_r23_e3_safe_pilot.py'
    spec=importlib.util.spec_from_file_location('r23_safe_pilot_util',source_file)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    return m.create_shadow(project,Path(__file__).resolve().parent/'configs',output_shadow=output)

def new_output_root(project):
    project=Path(project).resolve()
    assert project.name=='project_thesis_final'
    return project.parent/'IJIES_Paper2_PRIVATE'/'R2_3_E3_ROUTE_B_20261223'

def create_campaign_lock(pkg,output,source_code):
    output=Path(output);p=output/'R2_3_CAMPAIGN_LOCK.json'
    record={'route':'B','science_series':'new_same_code_replication_NOT_original_v31',
            'implementation_version':'3.3.0','script_sha256':sha(source_code),
            'seeds':SEEDS,'fit_count':FIT_COUNT,'evaluation_count':EVAL_COUNT,
            'package_protocol_sha256':sha(pkg/'protocol'/'ROUTE_B_EXECUTION_LOCK.json'),
            'source_split_sha256':SOURCE_SPLIT_SHA,'test_unlock_is_manual':True,
            'early_stop_patience':30,'lr_patience':5,'batch_size':32,'max_epochs':100,
            'learning_rate':0.00075,'label_smoothing':0.0}
    if p.exists():
        old=load_json(p);assert old==record,'Campaign lock mismatch — refusing incompatible resume'
    else:write_atomic(p,record)
    return record

def do_preflight(pkg,project,output=None,check_audio=False):
    fits,pairs,lock=verify_package(pkg)
    project=Path(project).resolve()
    assert (project/'DATA_CANONICAL_V2'/'manifests'/'analysis_manifest_final.csv').is_file()
    source=source_frames(project)
    result=audit_manifest_set(pkg,source)
    verify_folds(pkg,project)
    output=Path(output) if output is not None else new_output_root(project)
    shadow=shadow_root(project,output)
    create_campaign_lock(pkg,shadow,pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py')
    if check_audio:
        # Check existence only for TRAIN and VALIDATION files. No audio decoded or held-out tests accessed.
        fs=set()
        for f in fits:
            a,b=get_fit_data(pkg,source,f)
            fs.update(a['canonical_path'].astype(str));fs.update(b['canonical_path'].astype(str))
        missing=[x for x in fs if not Path(x).is_file()]
        assert not missing, f'{len(missing)} missing training/validation audio files; example {missing[0]}'
    report={'status':'PASS','mode':'preflight','models':len(fits),'pairs_planned':len(pairs),
            'train_validation_fingerprints':result,'pilot_folds_verified':10,
            'old_historical_v31_assumed_equivalent':False,
            'test_scoring_executed':False,'isolated_output':str(shadow)}
    write_atomic(shadow/'R2_3_PREFLIGHT_PASS.json',report)
    print(f"PASS: isolated v3.3 Route-B preflight; 85 model definitions; 80 test pairs not evaluated. Output: {shadow}")
    return shadow

def tf_pipeline(pkg,project,shadow,seed):
    source=pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py'
    spec=importlib.util.spec_from_file_location('ijies_r23_controlled_v33',source)
    m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
    assert m.PIPELINE_VERSION=='3.3.0'
    args=m.build_arg_parser().parse_args(['--mode','within_corpus_audit','--project-dir',str(shadow),
         '--seeds',str(seed),'--max-epochs','100','--batch-size','32','--early-stop-patience','30',
         '--lr-patience','5','--label-smoothing-epsilon','0'])
    args.seeds=m.parse_seeds(args.seeds)
    args.arf_candidates=m.parse_list(args.arf_candidates)
    args.lr_candidates=m.parse_float_list(args.lr_candidates)
    pipe=m.SERThesisPipeline(args);pipe.setup()
    assert pipe.INPUT_SHAPE==(448,128,1)
    cfg=pipe.frozen_e3_config()
    assert cfg['arf_mode']=='pcen' and cfg['label_smoothing']==0.0
    assert cfg['learning_rate']==0.00075 and cfg['model']=='cnn_lstm_attention'
    return m,pipe,cfg

def make_norm(pipe,train,signature,shadow,reference_key):
    d=Path(shadow)/'R2_3_ROUTE_B_NORMALIZATIONS';d.mkdir(parents=True,exist_ok=True)
    p=d/f'{reference_key}_{signature[:16]}.json'
    if p.exists():
        res=load_json(p);assert res['training_fingerprint']==signature
        return res
    count=0;ss=0.;ss2=0.
    for row in train.itertuples(index=False):
        wav=pipe.pad_or_center_crop(pipe.load_mono_16k(row.canonical_path))
        feature=pipe.waveform_to_feature(wav,'pcen').astype(np.float64)
        assert feature.shape==(448,128),('Bad feature dimensions',row.canonical_path)
        ss+=float(feature.sum());ss2+=float(np.square(feature).sum());count+=feature.size
    mean=ss/count;sd=max(ss2/count-mean**2,1e-12)**.5
    result={'feature_mean':mean,'feature_std':sd,'computed_from':'THIS MODEL TRAIN PARTITION ONLY',
            'training_fingerprint':signature,'feature_count':count,
            'training_n':len(train),'arf_mode':'pcen','normalization_version':'RouteB-v1'}
    write_atomic(p,result)
    return result

def training_paths(shadow,fit):
    return (Path(shadow)/'SER_EXPERIMENTS_V3'/'campaigns'/TRAINING_CAMPAIGN/
            f"{fit['model_id']}_seed{fit['seed']}")

def audit_training(pkg,project,shadow=None):
    fits,_,_=verify_package(pkg)
    shadow=Path(shadow) if shadow is not None else new_output_root(project)
    if not(shadow/'R2_3_PREFLIGHT_PASS.json').exists():fail('Missing preflight pass file')
    completed=[]
    incomplete=[]
    for f in fits:
        p=training_paths(shadow,f)
        comp=p/'models'/'training_complete.json'
        weights=p/'models'/'best.weights.h5'
        norm=Path(shadow)/'R2_3_ROUTE_B_NORMALIZATIONS'
        integfile=p/'models'/'IJIES_R2_3_MODEL_INTEGRITY.json'
        configfile=p/'results'/'experiment_config.json'
        if comp.is_file() and weights.is_file() and integfile.is_file() and configfile.is_file():
            row=load_json(comp)
            conf=load_json(configfile)
            integrity=load_json(integfile)
            assert row['logical_experiment_id']==f['model_id'],('completion model mismatch',f['model_id'])
            assert int(row['seed'])==int(f['seed'])
            assert row['pipeline_version']=='3.3.0'
            assert row['config_hash']==conf['config_hash']
            assert row['split_sha256']==integrity['norm_training_signature']
            assert integrity['model_id']==f['model_id'] and integrity['seed']==int(f['seed'])
            assert integrity['source_code_sha256']==sha(pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py')
            assert integrity['weights_sha256']==sha(weights)
            assert row['best_val_uar'] is not None
            completed.append({'model_id':f['model_id'],'seed':int(f['seed']),
                'weights_sha256':sha(weights),'best_epoch':row['best_epoch'],'best_val_uar':row['best_val_uar']})
        else:incomplete.append(f['model_id'])
    report={'status':'PASS' if len(completed)==FIT_COUNT else 'INCOMPLETE',
            'completed_n':len(completed),'required_n':FIT_COUNT,
            'model_checkpoints':completed,'missing':incomplete,'test_samples_scored_by_this_check':0}
    write_atomic(shadow/'R2_3_TRAINING_AUDIT.json',report)
    print(f"TRAINING AUDIT: {len(completed)}/{FIT_COUNT} models completed, {len(incomplete)} remaining. NO test evaluation.")
    return report

def run_fit(pkg,project,index,output=None):
    fits,_,_=verify_package(pkg)
    assert 1<=index<=len(fits)
    shadow=Path(output) if output is not None else new_output_root(project)
    assert (shadow/'R2_3_PREFLIGHT_PASS.json').is_file(),'Run preflight first'
    fit=fits[index-1]
    source=source_frames(project)
    train,val=get_fit_data(pkg,source,fit)
    assert not set(train.canonical_path)&set(val.canonical_path)
    assert 'test' not in set(train.get('split',pd.Series(dtype=str)).astype(str))
    assert 'test' not in set(val.get('split',pd.Series(dtype=str)).astype(str))
    seed=int(fit['seed'])
    signature=signatures(train,val)
    model_module,pipe,cfg=tf_pipeline(pkg,project,shadow,seed)
    norm=make_norm(pipe,train,signature,shadow,reference_key=fit['model_id'].removesuffix('_seed'+str(seed)))
    # single version, fixed recipe, train-only normalization, validation UAR for selection
    model,paths,done=pipe.train_one(
       campaign_name=TRAINING_CAMPAIGN,logical_experiment_id=fit['model_id'],
       config=cfg,seed=seed,train_dataframe=train,val_dataframe=val,
       normalization_override=norm,split_sha256=signature,training_dataset=clean_dataset(fit['dataset']))
    assert done['best_val_uar'] is not None
    wsha=sha(paths.best_weights)
    write_atomic(paths.model_dir/'IJIES_R2_3_MODEL_INTEGRITY.json',{
       'weights_sha256':wsha,'norm_training_signature':signature,
       'model_id':fit['model_id'],'seed':seed,'source_code_sha256':sha(pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py'),
       'train_count':len(train),'validation_count':len(val),'test_sample_scored':False})
    del model;gc.collect()
    print(f"PASS FIT {index}/{FIT_COUNT}: {fit['model_id']}; best_val_uar={done['best_val_uar']:.5f}; TEST UNUSED")

def do_eval(pkg,project,shadow,unlock):
    if unlock!=UNLOCK:fail('Refusing test evaluation without exact explicit one-shot unlock phrase')
    status=audit_training(pkg,project,shadow)
    if status['status']!='PASS':fail('Cannot unlock test set: not all 85 fits completed and checksummed')
    fits,pairs,_=verify_package(pkg)
    fits_by_id={x['model_id']:x for x in fits}
    source=source_frames(project)
    out=Path(shadow)/'R2_3_ROUTE_B_PAIRED_PREDICTIONS'
    out.mkdir(parents=True,exist_ok=True)
    import tensorflow as tf
    grouped={}
    for i,pair in enumerate(pairs,1):
        q=out/f'pair_{i:03d}_{pair["stage"]}_{clean_dataset(pair["target"])}_s{pair["subset"]}_seed{pair["seed"]}.csv'
        if q.exists():
            # A rerun never overwrites or silently accepts altered target-test outcomes.
            meta=load_json(q.with_suffix('.sha256.json'))
            assert meta['file_sha256']==sha(q),'Existing primary prediction file modified: halt'
            print('PRESERVED HASH-CHECKED evaluation:',q.name)
            continue
        parent=read_parent(pkg,pair['target'])
        test=partition_parent(parent,'test')
        # Exact membership validation was frozen in preflight.
        predictions={}
        for arm,model_id in [('source',pair['source_model']),('in_domain',pair['in_domain_model'])]:
            fit=fits_by_id[model_id]
            train,val=get_fit_data(pkg,source,fit)
            sig=signatures(train,val)
            seed=int(fit['seed'])
            _,pipe,cfg=tf_pipeline(pkg,project,shadow,seed)
            norm=make_norm(pipe,train,sig,shadow,reference_key=model_id.removesuffix('_seed'+str(seed)))
            paths=pipe.run_paths(TRAINING_CAMPAIGN,model_id+'_seed'+str(seed))
            assert paths.best_weights.is_file()
            integ=load_json(paths.model_dir/'IJIES_R2_3_MODEL_INTEGRITY.json')
            assert integ['weights_sha256']==sha(paths.best_weights)
            assert integ['norm_training_signature']==sig
            model=pipe.build_model(cfg['model']);model.load_weights(paths.best_weights)
            sequence=pipe.make_sequence(test,cfg,training=False,seed=seed,shuffle=False,normalization_override=norm)
            yt,yp,_=pipe.collect_predictions(model,sequence)
            assert np.array_equal(yt,np.asarray(test.label_id-1,dtype=int))
            predictions[arm]=yp
            del model,pipe;tf.keras.backend.clear_session();gc.collect()
        records=[]
        for j,x in enumerate(test.itertuples(index=False)):
            records.append({'canonical_path':x.canonical_path,'label_id':int(x.label_id),
                'speaker_id':str(getattr(x,'speaker_id','')),
                'source_pred':int(predictions['source'][j])+1,
                'in_domain_pred':int(predictions['in_domain'][j])+1,
                'stage':pair['stage'],'seed':pair['seed'],'subset':pair['subset'],
                'target':pair['target']})
        # No test decision feeds back into hyperparameters or model choice.
        df=pd.DataFrame(records)
        temp=q.with_suffix(q.suffix+'.tmp')
        df.to_csv(temp,index=False);os.replace(temp,q)
        write_atomic(q.with_suffix('.sha256.json'),{'file_sha256':sha(q),'pair_index':i,
            'target':pair['target'],'n_test':len(test),'stage':pair['stage'],
            'one_shot':True,'model_version':'3.3.0'})
        print(f'PASS PAIR {i}/{len(pairs)}: {q.name} ({len(test)} original fixed-test utterances)')
    print('All one-shot fixed-test evaluations completed or preserved. Analyse only after postcheck.')

def postcheck(pkg,project,shadow=None):
    sh=Path(shadow) if shadow else new_output_root(project)
    rep=audit_training(pkg,project,sh)
    _,pairs,_=verify_package(pkg)
    outs=list((sh/'R2_3_ROUTE_B_PAIRED_PREDICTIONS').glob('pair_*.csv'))
    for f in outs:
        meta=load_json(f.with_suffix('.sha256.json'))
        assert meta['file_sha256']==sha(f),'Altered primary prediction file'
        df=pd.read_csv(f,low_memory=False)
        assert len(df)==meta['n_test'] and set(df.label_id)==set(LABELS)
        assert df.canonical_path.is_unique
        assert df[['label_id','source_pred','in_domain_pred']].apply(lambda x:x.between(1,6).all()).all()
    report={'status':'PASS' if rep['status']=='PASS' and len(outs)==len(pairs) else 'INCOMPLETE',
            'n_fit_models':rep['completed_n'],'n_pair_predictions':len(outs),
            'expected_predictions':len(pairs),'original_v31_training_not_overwritten':True,
            'new_series_tag':TRAINING_CAMPAIGN}
    write_atomic(sh/'R2_3_ROUTE_B_EVALUATION_AUDIT.json',report)
    print(json.dumps(report,indent=2))
    return report


def group_schedule():
    # Newly constructed, speaker-disjoint supplementary folds (NOT original historical fixed tests).
    return [{'dataset':dataset,'fold':fold,'seed':seed,
        'model_id':f'E3_GROUP_{dataset}_fold{fold:02d}_seed{seed}'}
        for dataset in ('cremad','ravdess') for fold in range(1,6) for seed in (42,52,62)]

def group_frame(pkg,dataset,fold,partition):
    path=pkg/'speaker_folds'/f'{dataset}_speaker_fold_{fold:02d}.csv'
    proto=load_json(pkg/'speaker_folds'/'GROUP_FOLD_PROTOCOL.json')
    assert sha(path)==proto['fold_manifest_hashes'][path.name]
    frame=pd.read_csv(path,low_memory=False)
    assert set(frame.split)=={'train','validation','test'}
    speakers={s:set(frame.loc[frame.split==s,'speaker_id'].astype(str)) for s in ['train','validation','test']}
    assert not(speakers['train']&speakers['validation'] or speakers['train']&speakers['test'] or speakers['validation']&speakers['test'])
    return tidy_frame(frame.loc[frame.split==partition])

def group_paths(shadow,fit):
    return (Path(shadow)/'SER_EXPERIMENTS_V3'/'campaigns'/GROUP_CAMPAIGN/
            f"{fit['model_id']}_seed{fit['seed']}")

def group_fit(pkg,project,index,shadow):
    group=group_schedule()
    assert 1<=index<=len(group)
    fit=group[index-1]
    assert (shadow/'R2_3_PREFLIGHT_PASS.json').is_file(),'Preflight required'
    train=group_frame(pkg,fit['dataset'],fit['fold'],'train')
    val=group_frame(pkg,fit['dataset'],fit['fold'],'validation')
    # No test-row access inside training, only manifest membership used by preflight.
    sig=signatures(train,val)
    _,pipe,cfg=tf_pipeline(pkg,project,shadow,fit['seed'])
    norm=make_norm(pipe,train,sig,shadow,reference_key=fit['model_id'].removesuffix('_seed'+str(fit['seed'])))
    model,paths,done=pipe.train_one(
       campaign_name=GROUP_CAMPAIGN,
       logical_experiment_id=fit['model_id'],seed=fit['seed'],config=cfg,
       train_dataframe=train,val_dataframe=val,normalization_override=norm,
       split_sha256=sig,training_dataset=fit['dataset'])
    assert done['best_val_uar'] is not None
    write_atomic(paths.model_dir/'IJIES_R2_3_MODEL_INTEGRITY.json',{
        'weights_sha256':sha(paths.best_weights),'norm_training_signature':sig,
        'model_id':fit['model_id'],'seed':fit['seed'],
        'source_code_sha256':sha(pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py'),
        'train_count':len(train),'validation_count':len(val),'test_sample_scored':False})
    del model;gc.collect()
    print(f"PASS GROUP FIT {index}/30: {fit['model_id']}, validation UAR={done['best_val_uar']:.5f}, NO TEST")

def audit_group(pkg,project,shadow):
    completed=[]
    for fit in group_schedule():
        d=group_paths(shadow,fit)
        comp=d/'models'/'training_complete.json';w=d/'models'/'best.weights.h5'
        if comp.is_file() and w.is_file():
            meta=load_json(comp)
            assert meta['pipeline_version']=='3.3.0' and meta['logical_experiment_id']==fit['model_id']
            integ=load_json(d/'models'/'IJIES_R2_3_MODEL_INTEGRITY.json')
            cfg=load_json(d/'results'/'experiment_config.json')
            assert meta['config_hash']==cfg['config_hash']
            assert meta['split_sha256']==integ['norm_training_signature']
            assert integ['model_id']==fit['model_id'] and integ['seed']==fit['seed']
            assert integ['source_code_sha256']==sha(pkg/'source'/'ser_thesis_pipeline_v3_3_matched_domain_gap.py')
            assert integ['weights_sha256']==sha(w)
            completed.append({'model_id':fit['model_id'],'weights_sha256':sha(w)})
    result={'status':'PASS' if len(completed)==GROUP_FIT_COUNT else 'INCOMPLETE',
            'completed_n':len(completed),'required_n':GROUP_FIT_COUNT,
            'test_scored_by_this_check':False,'models':completed}
    write_atomic(shadow/'R2_3_GROUP_TRAINING_AUDIT.json',result)
    print(f"GROUP AUDIT: {len(completed)}/30 supplementary target-domain models complete. No tests scored.")
    return result

def group_evaluate(pkg,project,shadow,unlock):
    if unlock!=UNLOCK:fail('Explicit one-shot test unlock is required')
    assert audit_training(pkg,project,shadow)['status']=='PASS','Source full models not all complete'
    assert audit_group(pkg,project,shadow)['status']=='PASS','Group models not all complete'
    source=source_frames(project)
    fits=args_csv(pkg/'protocol'/'IJIES_R2_3_All_5Seed_85Fit_Schedule.csv')
    by_id={x['model_id']:x for x in fits}
    out=Path(shadow)/'R2_3_ROUTE_B_GROUPED_PREDICTIONS';out.mkdir(parents=True,exist_ok=True)
    import tensorflow as tf
    for j,g in enumerate(group_schedule(),1):
        path=out/f"group_{g['dataset']}_fold{g['fold']:02d}_seed{g['seed']}.csv"
        if path.exists():
            meta=load_json(path.with_suffix('.sha256.json'))
            assert meta['file_sha256']==sha(path),'Existing grouped prediction altered'
            print('PRESERVED HASH-CHECKED group evaluation',path.name);continue
        test=group_frame(pkg,g['dataset'],g['fold'],'test')
        source_id=f"E3_source_full_seed{g['seed']}"
        outputs={}
        for arm in ('source','in_domain'):
            if arm=='source':
                f=by_id[source_id]; train,val=get_fit_data(pkg,source,f)
                model_path=training_paths(shadow,f)
                norm_reference=source_id.removesuffix('_seed'+str(g['seed']))
            else:
                train=group_frame(pkg,g['dataset'],g['fold'],'train')
                val=group_frame(pkg,g['dataset'],g['fold'],'validation')
                model_path=group_paths(shadow,g)
                norm_reference=g['model_id'].removesuffix('_seed'+str(g['seed']))
            sig=signatures(train,val)
            _,pipe,cfg=tf_pipeline(pkg,project,shadow,g['seed'])
            norm=make_norm(pipe,train,sig,shadow,reference_key=norm_reference)
            weights=model_path/'models'/'best.weights.h5'
            integ=load_json(model_path/'models'/'IJIES_R2_3_MODEL_INTEGRITY.json')
            assert integ['weights_sha256']==sha(weights) and integ['norm_training_signature']==sig
            model=pipe.build_model(cfg['model']);model.load_weights(weights)
            test_seq=pipe.make_sequence(test,cfg,training=False,shuffle=False,seed=g['seed'],normalization_override=norm)
            y,p,_=pipe.collect_predictions(model,test_seq)
            assert np.array_equal(y,np.asarray(test.label_id-1,dtype=int))
            outputs[arm]=p
            del model,pipe;tf.keras.backend.clear_session();gc.collect()
        df=pd.DataFrame({'canonical_path':test.canonical_path,
            'speaker_id':test.speaker_id,'label_id':test.label_id,
            'source_pred':outputs['source']+1,'in_domain_pred':outputs['in_domain']+1,
            'dataset':g['dataset'],'fold':g['fold'],'seed':g['seed']})
        tmp=path.with_name(path.name+'.tmp');df.to_csv(tmp,index=False);os.replace(tmp,path)
        write_atomic(path.with_suffix('.sha256.json'),{'file_sha256':sha(path),
            'n_test':len(test),'dataset':g['dataset'],'fold':g['fold'],'seed':g['seed'],
            'one_shot':True,'model_version':'3.3.0'})
        print(f'GROUP PAIR {j}/30: {path.name} ({len(test)} held-out utterances)')
    print('Finished group-held-out supplementary predictions; never mix with historical fixed-test table.')

def group_postcheck(pkg,project,shadow):
    g=audit_group(pkg,project,shadow)
    out=Path(shadow)/'R2_3_ROUTE_B_GROUPED_PREDICTIONS'
    files=list(out.glob('group_*_fold*_seed*.csv'))
    n=len(files)
    for f in files:
        meta=load_json(f.with_suffix('.sha256.json'))
        assert meta['file_sha256']==sha(f)
        a=pd.read_csv(f,low_memory=False)
        assert len(a)==meta['n_test'] and a.canonical_path.is_unique
        assert set(a.label_id)==set(LABELS)
    result={'status':'PASS' if g['status']=='PASS' and n==GROUP_EVAL_COUNT else 'INCOMPLETE',
            'group_model_count':g['completed_n'],'speaker_held_out_pairs':n,
            'speaker_fold_count':10,'primary_fixed_tests_preserved':True}
    write_atomic(shadow/'R2_3_GROUP_EVALUATION_AUDIT.json',result)
    print(json.dumps(result,indent=2));return result

def cli():
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['package-check','preflight','fit','audit-train','evaluate','postcheck','group-fit','group-audit','group-evaluate','group-postcheck'])
    p.add_argument('--package-root',required=True)
    p.add_argument('--project-root',default='.')
    p.add_argument('--output-root',default=None)
    p.add_argument('--fit-index',type=int,default=None,help='1-based primary or group fit index; one fit per invocation; safe resume')
    p.add_argument('--check-audio-paths',action='store_true',help='Check only TRAIN/VAL filenames, never decode tests')
    p.add_argument('--unlock-test',default='',help='Requires exact one-shot phrase')
    a=p.parse_args()
    pkg=package_root(a.package_root)
    if a.command=='package-check':verify_package(pkg);return
    if a.command=='preflight':do_preflight(pkg,a.project_root,a.output_root,a.check_audio_paths);return
    out=Path(a.output_root) if a.output_root else new_output_root(a.project_root)
    if a.command=='fit':
        assert a.fit_index is not None,'--fit-index REQUIRED';run_fit(pkg,a.project_root,a.fit_index,out)
    elif a.command=='audit-train':audit_training(pkg,a.project_root,out)
    elif a.command=='evaluate':do_eval(pkg,a.project_root,out,a.unlock_test)
    elif a.command=='postcheck':postcheck(pkg,a.project_root,out)
    elif a.command=='group-fit':
        assert a.fit_index is not None;group_fit(pkg,a.project_root,a.fit_index,out)
    elif a.command=='group-audit':audit_group(pkg,a.project_root,out)
    elif a.command=='group-evaluate':group_evaluate(pkg,a.project_root,out,a.unlock_test)
    elif a.command=='group-postcheck':group_postcheck(pkg,a.project_root,out)

if __name__=='__main__':cli()
