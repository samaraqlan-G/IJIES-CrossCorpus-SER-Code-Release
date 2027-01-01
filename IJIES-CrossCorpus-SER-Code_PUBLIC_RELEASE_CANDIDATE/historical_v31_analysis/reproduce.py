#!/usr/bin/env python3
"""Recompute the exact published *analysis* from sanitized frozen prediction tables.
No model training or raw audio is needed. This cannot recreate the historical model weights.
"""
import argparse,subprocess,sys
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument('--reps',type=int,default=10000,help='Number of Monte Carlo/bootstrap draws; 10000 for canonical')
parser.add_argument('--skip-speaker',action='store_true')
a=parser.parse_args()
root=Path(__file__).resolve().parent
(root/'recomputed').mkdir(exist_ok=True)
cmds=[
 [sys.executable,str(root/'scripts/reproduce_prediction_frequency_and_covariance.py'),'--input-dir',str(root/'frozen_predictions'),'--output-dir',str(root/'recomputed')],
 [sys.executable,str(root/'scripts/reproduce_exact_UAR.py'),'--reporting-root',str(root),'--reps',str(a.reps),'--out',str(root/'recomputed/exact_UAR.csv')]
]
if not a.skip_speaker:
 cmds.append([sys.executable,str(root/'scripts/reproduce_speaker_sensitivity.py'),'--input-root',str(root/'frozen_predictions'),'--output-dir',str(root/'recomputed'),'--reps',str(a.reps),'--seed','20261222'])
for c in cmds:
 print('+',' '.join(map(str,c)),flush=True)
 subprocess.run(c,check=True)
print('Reproducibility pipeline finished successfully')
