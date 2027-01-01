#!/usr/bin/env python3
"""R2.4-B frozen WavLM-Base-Plus source/in-domain SER diagnostic.

A real run requires audio + Colab GPU + download of Hugging Face weights.
No current numerical results are contained in this package. Do not claim training
until results status is independently verified. All experiment head models have
identical fixed hyperparameters, and target tests are evaluated only after all
validation-UAR-selected heads have been saved.
"""
import argparse, collections, csv, hashlib, json, os, random, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np

MODEL_NAME='microsoft/wavlm-base-plus'
SR=16000
SAMPLES=72000
EMOTIONS=['Angry','Sad','Neutral','Happy','Disgust','Fear']


def sha_file(p, block=1<<20):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(block),b''):h.update(b)
    return h.hexdigest()


def sha_text(s):return hashlib.sha256(s.encode('utf-8')).hexdigest()


def config():
    # Preregistered fixed specification: do not tune against target-test UAR.
    return {'head':'mean+std_pool_2xD_MLP256','width':256,'dropout':0.2,
            'optimizer':'AdamW','lr':1e-3,'weight_decay':0.01,
            'batch_size':64,'epochs':100,'patience':15,'improvement_tol':1e-6,
            'standardization':'train_only_featurewise_zscore','class_weights':'train_only_inverse_frequency',
            'label_smoothing':0.0,'waveform_aug':False,'specaugment':False,
            'max_samples':SAMPLES,'sample_rate':SR,'crop':'center','pad':'center',
            'encoder_frozen':True,'wavlm_layer':'last_hidden_state',
            'pooling':'mean_and_std_over_valid_centered_frames',
            'seeds':[42,52,62]}


def resolve_audio(record,root):
    old=record['canonical_path'].replace('\\','/')
    magic='/DATA_CANONICAL_V2/six_class/'
    assert magic in old,('Unexpected canonical path',old)
    rel=old.split(magic,1)[1]
    path=(Path(root)/rel).resolve();root=Path(root).resolve()
    assert path==root or root in path.parents,('outside dataset root',path)
    return path


def fix_length(wave):
    wave=np.asarray(wave,dtype=np.float32)
    n=len(wave)
    if n>=SAMPLES:
        start=(n-SAMPLES)//2
        return wave[start:start+SAMPLES],0,SAMPLES
    pad_left=(SAMPLES-n)//2
    out=np.zeros(SAMPLES,dtype=np.float32)
    out[pad_left:pad_left+n]=wave
    return out,pad_left,n


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    import math
    x,sr=sf.read(str(path),dtype='float32',always_2d=True)
    x=np.mean(x,axis=1)
    if sr!=SR:
        g=math.gcd(sr,SR)
        x=resample_poly(x,SR//g,sr//g).astype(np.float32)
    assert np.isfinite(x).all() and len(x)>0,(path,'bad audio')
    return fix_length(x)


def choose_encoder_revision(out_root):
    from huggingface_hub import model_info
    file=Path(out_root)/'encoder_LOCK.json'
    if file.exists():
        lock=json.loads(file.read_text(encoding='utf8'))
        assert lock['model']==MODEL_NAME and len(lock['commit_sha'])==40
        return lock
    commit=model_info(MODEL_NAME).sha
    assert isinstance(commit,str) and len(commit)==40
    lock={'model':MODEL_NAME,'commit_sha':commit,'sample_rate':SR,
          'waveform_samples':SAMPLES,'encoder_frozen':True,'layer':'last_hidden_state',
          'pooled':'mean+std_valid_frames','created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    Path(out_root).mkdir(parents=True,exist_ok=True)
    file.write_text(json.dumps(lock,indent=2),encoding='utf8')
    return lock


def setup_encoder(lock,device):
    # No weights are fetched until extract is explicitly run.
    from transformers import AutoFeatureExtractor, WavLMModel
    import torch
    extractor=AutoFeatureExtractor.from_pretrained(lock['model'],revision=lock['commit_sha'])
    model=WavLMModel.from_pretrained(lock['model'],revision=lock['commit_sha'])
    model.eval().to(device)
    model.requires_grad_(False)
    assert all(not p.requires_grad for p in model.parameters())
    return extractor,model


def extract_batch(samples,processor,model,device):
    """Pool the last hidden state over non-padding frame centers, keeping the encoder frozen."""
    import torch
    waves=[w for w,_,_ in samples]
    signal=processor(waves,sampling_rate=SR,return_tensors='pt',padding=False)
    inp=signal['input_values'].to(device)
    with torch.inference_mode():
        h=model(input_values=inp).last_hidden_state.float().cpu().numpy()
    features=[]
    frames=h.shape[1]
    centers=(np.arange(frames,dtype=np.float64)+0.5)*SAMPLES/frames
    for i,(_,start,valid) in enumerate(samples):
        keep=(centers>=start)&(centers<start+valid)
        if not keep.any():keep[frames//2]=True
        matrix=h[i,keep]
        z=np.concatenate([np.mean(matrix,axis=0),np.std(matrix,axis=0,ddof=0)]).astype(np.float32)
        if not np.isfinite(z).all():raise ValueError('Nonfinite embedding at batch index '+str(i))
        features.append(z)
    return features


def extract(args,plan):
    import torch
    import platform
    import importlib.metadata as md
    out=Path(args.output_root);out.mkdir(parents=True,exist_ok=True)
    lock=choose_encoder_revision(out)
    vector_dir=out/'features'/lock['commit_sha'];vector_dir.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if args.require_gpu and device.type!='cuda':raise RuntimeError('CUDA GPU required for this extraction')
    processor,model=setup_encoder(lock,device)
    report_env={'python':platform.python_version(),'torch':torch.__version__,'device':str(device),
                'gpu_name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                'packages':{a:md.version(a) for a in ['transformers','huggingface-hub','soundfile','scipy','numpy']}}
    (out/'environment_EXTRACT.json').write_text(json.dumps(report_env,indent=2),encoding='utf8')
    ids=sorted(plan['files']);missing=[]
    for fileid in ids:
        rec=plan['files'][fileid]
        if not (vector_dir/f'{rec["sha256"]}.npy').exists():missing.append(fileid)
    print('Features to extract',len(missing),'of',len(ids),flush=True)
    processed=0
    for ix in range(0,len(missing),args.extract_batch_size):
        group=missing[ix:ix+args.extract_batch_size]
        samples=[]
        for fileid in group:
            rec=plan['files'][fileid]
            audio=resolve_audio(rec,args.audio_root)
            if not audio.exists():raise FileNotFoundError(str(audio))
            if args.check_audio_hash:
                expected=rec['canonical_sha256'] or rec['sha256']
                got=sha_file(audio)
                if got!=expected:raise ValueError(f'Audio hash mismatch {fileid}: expected {expected} got {got}')
            samples.append(load_audio(audio))
        vectors=extract_batch(samples,processor,model,device)
        for fileid,feat in zip(group,vectors):
            path=vector_dir/f'{plan["files"][fileid]["sha256"]}.npy'
            with tempfile.NamedTemporaryFile(dir=vector_dir,suffix='.npy',delete=False) as tmp:
                np.save(tmp,feat);tempname=tmp.name
            os.replace(tempname,path);processed+=1
        if (ix//args.extract_batch_size)%50==0:
            print('Cached new',processed,'/',len(missing),flush=True)
    assert all((vector_dir/(plan['files'][f]['sha256']+'.npy')).exists() for f in ids)
    feat_size=len(np.load(vector_dir/(plan['files'][ids[0]]['sha256']+'.npy')))
    report={'stage':'extraction_complete','n_unique_clips':len(ids),'n_new':processed,
            'embed_dim':feat_size,'encoder_commit':lock['commit_sha'],
            'gpu':str(device),'hash_check_enabled':args.check_audio_hash,
            'time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    (out/'extraction_complete.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2))


def load_feat(fileid,plan,feat_dir):
    rec=plan['files'][fileid]
    p=feat_dir/(rec['sha256']+'.npy')
    if not p.exists():raise FileNotFoundError(f'Missing frozen SSL feature for {fileid}. Run extract first.')
    x=np.load(p,allow_pickle=False)
    if x.ndim!=1 or not np.isfinite(x).all():raise ValueError('Invalid feature '+fileid)
    return x


def prepare_arrays(ids,plan,feat_dir):
    X=np.stack([load_feat(q,plan,feat_dir) for q in ids],axis=0)
    y=np.asarray([plan['files'][q]['label'] for q in ids],dtype=np.int64)
    return X,y


def uar(y,p):
    assert len(y)==len(p)
    cm=np.zeros((6,6),dtype=np.int64)
    for a,b in zip(y,p):cm[int(a),int(b)]+=1
    n=cm.sum(1)
    # The fixed frozen cohorts contain all six emotions.
    if np.any(n==0):raise ValueError('UAR undefined: absent class')
    return float(np.mean(np.diag(cm)/n))


def fit_head(train_x,train_y,val_x,val_y,seed,params,save_path):
    # Target-test embeddings/labels MUST NOT enter this function.
    import torch
    from torch import nn
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    mu=np.mean(train_x,axis=0,dtype=np.float64).astype(np.float32)
    sd=np.std(train_x,axis=0,dtype=np.float64).astype(np.float32)
    sd=np.maximum(sd,1e-5)
    tx=((train_x-mu)/sd).astype(np.float32);vx=((val_x-mu)/sd).astype(np.float32)
    c=np.bincount(train_y,minlength=6)
    assert (c>0).all() and np.bincount(val_y,minlength=6).min()>0
    weights=c.sum()/(6*np.maximum(c,1))
    weights=weights/np.mean(weights)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net=nn.Sequential(nn.Linear(train_x.shape[1],params['width']),nn.GELU(),
                      nn.Dropout(params['dropout']),nn.Linear(params['width'],6)).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=params['lr'],weight_decay=params['weight_decay'])
    loss=nn.CrossEntropyLoss(weight=torch.as_tensor(weights,dtype=torch.float32,device=device))
    xtr=torch.tensor(tx,device=device);ytr=torch.tensor(train_y,device=device)
    xva=torch.tensor(vx,device=device)
    best=-np.inf; best_epoch=-1;wait=0;hist=[]
    save_path.parent.mkdir(parents=True,exist_ok=True)
    for ep in range(1,params['epochs']+1):
        net.train(); g=torch.Generator(device='cpu');g.manual_seed(seed*10000+ep)
        ix=torch.randperm(len(train_y),generator=g)
        for idx in ix.split(params['batch_size']):
            z=idx.to(device);opt.zero_grad(set_to_none=True)
            l=loss(net(xtr[z]),ytr[z]);l.backward();opt.step()
        net.eval()
        with torch.no_grad():pred=net(xva).argmax(dim=1).cpu().numpy()
        score=uar(val_y,pred)
        hist.append({'epoch':ep,'validation_uar':score})
        if score>best+params['improvement_tol']:
            best=score;best_epoch=ep;wait=0
            torch.save({'state_dict':net.state_dict(),'mu':mu,'sd':sd,'seed':seed,
                        'best_epoch':ep,'best_validation_uar':score,'params':params},save_path)
        else:
            wait+=1
            if wait>=params['patience']:break
    assert save_path.exists()
    return {'best_epoch':best_epoch,'best_validation_uar':best,'epochs_completed':ep,'history':hist}


def predict_head(X,checkpoint_path):
    import torch
    from torch import nn
    c=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
    z=((X-c['mu'])/c['sd']).astype(np.float32)
    net=nn.Sequential(nn.Linear(X.shape[1],c['params']['width']),nn.GELU(),
                      nn.Dropout(c['params']['dropout']),nn.Linear(c['params']['width'],6))
    net.load_state_dict(c['state_dict']);net.eval()
    with torch.inference_mode():res=net(torch.tensor(z)).argmax(1).numpy()
    return res


def do_train(args,plan):
    out=Path(args.output_root)
    lock=json.loads((out/'encoder_LOCK.json').read_text())
    feat_dir=out/'features'/lock['commit_sha']
    params=config();cfg_hash=sha_text(json.dumps(params,sort_keys=True)+lock['commit_sha']+'R24B-frozen-v1')
    checkpoints=out/'classifiers'/cfg_hash;checkpoints.mkdir(parents=True,exist_ok=True)
    assert all(len(set(m['train'])&set(m['validation']))==0 for m in plan['models'].values())
    results={}
    for i,(name,m) in enumerate(sorted(plan['models'].items()),1):
        save=checkpoints/(name+'.pt')
        if save.exists():
            r={'status':'previously_trained','checkpoint_sha256':sha_file(save)}
        else:
            trainX,trainY=prepare_arrays(m['train'],plan,feat_dir)
            valX,valY=prepare_arrays(m['validation'],plan,feat_dir)
            r=fit_head(trainX,trainY,valX,valY,m['seed'],params,save)
            r.update({'status':'trained','checkpoint_sha256':sha_file(save)})
        r['model_id']=name;r['seed']=m['seed']
        results[name]=r
        print('fit',i,'/',len(plan['models']),name,r['status'],flush=True)
        (out/'TRAINING_REGISTRY.json').write_text(json.dumps(results,indent=2),encoding='utf8')
    assert len(results)==51
    (out/'ALL_MODELS_TRAINED.ok').write_text('all 51 model checkpoints present, independent of test evaluation\n')
    print('Completed all preregistered fits; you may now invoke evaluate.')


def evaluate(args,plan):
    out=Path(args.output_root)
    if not (out/'ALL_MODELS_TRAINED.ok').exists():raise RuntimeError('Train all 51 heads before test evaluation')
    lock=json.loads((out/'encoder_LOCK.json').read_text())
    feat_dir=out/'features'/lock['commit_sha']
    cfg_hash=sha_text(json.dumps(config(),sort_keys=True)+lock['commit_sha']+'R24B-frozen-v1')
    checkpoints=out/'classifiers'/cfg_hash
    assert all((checkpoints/(name+'.pt')).exists() for name in plan['models'])
    pred_dir=out/'paired_predictions';pred_dir.mkdir(parents=True,exist_ok=True)
    report=[]
    for p in plan['pairs']:
        key=f"{p['stage']}_{p['target']}_sub{p['subset_seed']}_seed{p['model_seed']}"
        outfile=pred_dir/(key+'.csv')
        X,y=prepare_arrays(p['test'],plan,feat_dir)
        sp=predict_head(X,checkpoints/(p['source_model']+'.pt'))
        tp=predict_head(X,checkpoints/(p['target_model']+'.pt'))
        with outfile.open('w',newline='',encoding='utf8') as f:
            w=csv.writer(f)
            w.writerow(['file_id','target','stage','subset_seed','model_seed','true_class_index','source_pred','target_pred'])
            for fileid,truth,a,b in zip(p['test'],y,sp,tp):
                w.writerow([fileid,p['target'],p['stage'],p['subset_seed'],p['model_seed'],truth,int(a),int(b)])
        src=uar(y,sp);tgt=uar(y,tp)
        report.append({'stage':p['stage'],'target':p['target'],'subset_seed':p['subset_seed'],
                       'seed':p['model_seed'],'source_model':p['source_model'],'target_model':p['target_model'],
                       'n_test':len(y),'source_uar':src,'in_domain_uar':tgt,
                       'delta_uar':tgt-src,'output_sha256':sha_file(outfile)})
        print('evaluated',key,'delta_uar',round(tgt-src,6),flush=True)
    with (out/'WavLM_R2_4B_run_level_metrics.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(report[0]));w.writeheader();w.writerows(report)
    (out/'EVALUATION_COMPLETE.json').write_text(json.dumps({'n_runs':len(report),
            'encoder_commit':lock['commit_sha'],'feature_params':config(),
            'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())},indent=2),encoding='utf8')
    assert len(report)==48
    print('Output scores are NEW experiment outputs; do not merge with frozen E3 results without separate inference audit.')


def selftest():
    # Synthetic-only test: no actual corpus, WavLM weights, or experimental performance.
    import torch
    rng=np.random.default_rng(3107)
    X=rng.normal(size=(72,16)).astype(np.float32)
    y=np.repeat(np.arange(6),12).astype(np.int64)
    X[y==0,0]+=0.8
    tr=np.concatenate([np.arange(k*12,k*12+8) for k in range(6)])
    va=np.concatenate([np.arange(k*12+8,(k+1)*12) for k in range(6)])
    assert len(tr)==48 and len(va)==24 and set(tr).isdisjoint(set(va))
    with tempfile.TemporaryDirectory() as td:
        cp=Path(td)/'head.pt'
        cfg=config();cfg.update({'width':8,'epochs':4,'patience':3,'batch_size':12})
        r=fit_head(X[tr],y[tr],X[va],y[va],1,cfg,cp)
        pred=predict_head(X[va],cp)
        assert pred.shape==(24,) and cp.exists()
        assert 0.0<=r['best_validation_uar']<=1.0
        print('SYNTHETIC ONLY: fit/predict/validation tie-rule test PASS; epoch',r['best_epoch'])


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command',choices=['audit','extract','train','evaluate','selftest'])
    ap.add_argument('--package-root',default=str(Path(__file__).resolve().parent))
    ap.add_argument('--output-root',default='./results/wavlm')
    ap.add_argument('--audio-root',default='./data/six_class')
    ap.add_argument('--check-audio-hash',action='store_true',default=False)
    ap.add_argument('--require-gpu',action='store_true',default=False)
    ap.add_argument('--extract-batch-size',type=int,default=8)
    args=ap.parse_args()
    if args.command=='selftest':selftest();return
    from plan_audit import build
    plan=build(Path(args.package_root))
    if args.command=='audit':
        print(json.dumps({'clips':len(plan['files']),'train_jobs':len(plan['models']),
                          'paired_evaluations':len(plan['pairs'])},indent=2));return
    if args.command=='extract':extract(args,plan)
    if args.command=='train':do_train(args,plan)
    if args.command=='evaluate':evaluate(args,plan)

if __name__=='__main__':main()
