#!/usr/bin/env python3
"""Heuristic safety scanner. Passing is NOT a license/consent clearance."""
from pathlib import Path
import re,sys
root=Path(__file__).resolve().parents[1]
ban_ext={'.wav','.mp3','.flac','.ogg','.h5','.hdf5','.pt','.pth','.safetensors','.npy','.npz','.pkl','.joblib'}
errors=[];warnings=[]
for p in root.rglob('*'):
    if not p.is_file() or p.is_symlink():continue
    rel=p.relative_to(root).as_posix()
    if '.git/' in '/'+rel: continue
    if p.suffix.lower() in ban_ext:errors.append(f'Binary/unsafe extension: {rel}')
    if p.suffix.lower() in {'.csv','.md','.json','.txt','.py','.yaml','.yml','.toml','.cff'}:
        s=p.read_text(encoding='utf-8',errors='replace')
        if re.search(r'gh[pousr]_[A-Za-z0-9_]{20,}',s):errors.append(f'Possible GitHub token in {rel}')
        if re.search(r'(?i)(api[_-]?key|auth[_-]?token|access[_-]?token|password)\s*[=:]\s*[\"\']?[^\"\'\s]{12,}',s):warnings.append(f'Review possible credential in {rel}')
        if rel.startswith('evidence_v33/') and rel.endswith('.csv'):
            if any(x in s for x in ['/content/drive/', '/Users/', 'MyDrive/', '\\Users\\']):errors.append(f'Raw path in {rel}')
            if 'canonical_path' in s or 'speaker_id' in s:errors.append(f'Raw key header in {rel}')
print('Heuristic scan: errors',len(errors),'warnings',len(warnings))
for x in errors:print('ERROR',x)
for x in warnings:print('REVIEW',x)
if errors:sys.exit(1)
print('PASS technical screening (not public-release authorization)')
