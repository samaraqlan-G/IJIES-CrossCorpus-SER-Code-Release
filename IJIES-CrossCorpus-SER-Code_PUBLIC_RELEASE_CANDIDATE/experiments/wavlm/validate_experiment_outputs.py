#!/usr/bin/env python3
"""No retraining; reviewer-style gate for completed WavLM R2.4-B outputs."""
import argparse,csv,hashlib,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from plan_audit import build,TARGETS
from ssl_wavlm_runner import config,sha_text,sha_file,uar


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--package-root',default=str(Path(__file__).parent))
    p.add_argument('--output-root',required=True)
    args=p.parse_args();root=Path(args.output_root)
    plan=build(Path(args.package_root))
    lock=json.loads((root/'encoder_LOCK.json').read_text())
    chk_dir=root/'classifiers'/sha_text(json.dumps(config(),sort_keys=True)+lock['commit_sha']+'R24B-frozen-v1')
    assert len(list(chk_dir.glob('*.pt')))==51,'wrong checkpoint count; do not report as completed'
    registry=json.loads((root/'TRAINING_REGISTRY.json').read_text())
    for model in plan['models']:
        p=chk_dir/(model+'.pt')
        assert p.exists() and sha_file(p)==registry[model]['checkpoint_sha256'],('checkpoint changed',model)
    model_run_prediction=defaultdict(list)
    collected=[]
    test_id_sets={}
    for rec in plan['pairs']:
        run_id=f"{rec['stage']}_{rec['target']}_sub{rec['subset_seed']}_seed{rec['model_seed']}"
        fname=root/'paired_predictions'/(run_id+'.csv')
        with open(fname,newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
        expect=rec['test']
        assert len(rows)==len(expect)
        assert [r['file_id'] for r in rows]==expect,(run_id,'test observations mismatch')
        assert len(set(expect))==len(expect)
        tr=np.asarray([int(r['true_class_index']) for r in rows]);
        s=np.asarray([int(r['source_pred']) for r in rows]); t=np.asarray([int(r['target_pred']) for r in rows])
        assert all(0<=n<=5 for n in tr.tolist()+s.tolist()+t.tolist())
        assert all(plan['files'][fid]['label']==int(r['true_class_index']) for fid,r in zip(expect,rows))
        test_id_sets.setdefault(rec['target'],tuple(expect))
        assert test_id_sets[rec['target']]==tuple(expect)
        model_run_prediction[(rec['target'],rec['model_seed'],rec['source_model'])].append(s.tolist())
        model_run_prediction[(rec['target'],rec['model_seed'],rec['target_model'])].append(t.tolist())
        collected.append({'stage':rec['stage'],'target':rec['target'],'subset_seed':rec['subset_seed'],
                          'model_seed':rec['model_seed'],'n_test':len(rows),
                          'source_uar':uar(tr,s),'target_uar':uar(tr,t),'delta_uar':uar(tr,t)-uar(tr,s),
                          'prediction_sha256':sha_file(fname)})
    assert len(collected)==48
    for key,arr in model_run_prediction.items():
        assert all(a==arr[0] for a in arr),('reused model changed predictions',key)
    details={'result':'PASS','frozen_encoder':lock['model'],'encoder_commit_sha':lock['commit_sha'],
             'verified_checkpoints':51,'verified_paired_runs':48,'same_target_test_across_stages':True,
             'same_reused_model_predictions':True,'not_an_E3_retraining':True,
             'stageA_runs':12,'stageB_runs':36,
             'target_test_counts':{k:len(v) for k,v in test_id_sets.items()}}
    (root/'REVIEWER_RELEASE_QA.json').write_text(json.dumps(details,indent=2),encoding='utf8')
    with (root/'VERIFIED_R2_4B_run_level_metrics.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(collected[0]));writer.writeheader();writer.writerows(collected)
    print(json.dumps(details,indent=2))

if __name__=='__main__':main()
