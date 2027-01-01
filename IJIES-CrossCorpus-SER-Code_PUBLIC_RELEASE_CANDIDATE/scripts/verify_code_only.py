#!/usr/bin/env python3
"""Code-only candidate hash and forbidden-content verification, standard-library only."""
from pathlib import Path
from hashlib import sha256
import csv,re
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'SHA256_PUBLIC_CODE.csv').open(encoding='utf-8',newline='')))
actual={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file() and not p.is_symlink()}
assert len(rows)>0
assert set(actual)=={r['path'] for r in rows}|{'SHA256_PUBLIC_CODE.csv'}, 'Missing or extra files'
for row in rows:
    p=actual[row['path']]
    b=p.read_bytes()
    assert len(b)==int(row['size_bytes']),f'Wrong byte count: {row["path"]}'
    assert sha256(b).hexdigest()==row['sha256'],f'Wrong SHA-256: {row["path"]}'
    assert not any(x in row['path'] for x in ('frozen_predictions/','evidence_v33/','manifests/','private_archive/'))
    assert p.suffix.lower() not in {'.wav','.mp3','.flac','.h5','.hdf5','.pt','.pth','.safetensors','.pkl','.npy','.npz'}
    if p.suffix in {'.py','.md','.json','.csv','.txt','.cff'}:
        s=b.decode('utf-8',errors='replace')
        assert not re.search(r'gh[pousr]_[A-Za-z0-9_]{20,}',s),f'Possible GitHub token: {p}'
        if p.suffix=='.py':
            assert not re.search('/' + 'content/drive/' + 'MyDrive/',s),f'Unmodified Colab path: {p}'
print(f'PASS: {len(rows)} SHA-256-verified code-only files; no record-level prediction tables or raw audio.')
