#!/usr/bin/env python3
"""End-to-end source versus parallel byte-for-byte prediction verification."""
import hashlib
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parent
ORIGINAL = BASE/'figure6_exhaustive.py'
PARALLEL = BASE/'figure6_exhaustive_parallel.py'
INPUT = BASE/'figure6_grid.json'


def rows(path):
    db = sqlite3.connect(str(path/'figure6_exhaustive.sqlite3'))
    try:
        return db.execute('''SELECT * FROM evaluations ORDER BY
                family,tuning_key,Ra,Ri,Wa_tenths,Wi_tenths,horizon,write_percentage,projection_seed''').fetchall()
    finally:
        db.close()


def run(cmd):
    print('+', ' '.join(map(str,cmd)),flush=True)
    subprocess.run(cmd,check=True,cwd=BASE)


def main():
    for q in (ORIGINAL, PARALLEL, INPUT):
        if not q.exists():
            raise FileNotFoundError(f'Required file missing: {q}')
    grid=json.loads(INPUT.read_text(encoding='utf-8'))
    grid['spatial_parameters']={'Ra':[1],'Ri':[2],'weights_tenths':[2,9],
        'require_Ra_less_than_Ri':True, 'require_Wa_greater_than_Wi':True}
    grid['family_tunings']={'sigmoid':[0.75,30.0],'step':[0.65,1.4]}
    with TemporaryDirectory(prefix='fig6_equivalence_') as d:
        root=Path(d)
        gpath=root/'grid_test.json'
        gpath.write_text(json.dumps(grid,indent=2)+'\n', encoding='utf-8')
        serial=root/'serial'
        parallel=root/'parallel'
        run([sys.executable,str(ORIGINAL),'--grid',str(gpath),'--out',str(serial)])
        run([sys.executable,str(PARALLEL),'--grid',str(gpath),'--out',str(parallel),'--workers','2','--chunk-groups','2'])
        a,b=rows(serial),rows(parallel)
        if a!=b:
            differences=sum(x!=y for x,y in zip(a,b))+abs(len(a)-len(b))
            raise AssertionError(f'Serial/parallel mismatch: {len(a)} vs {len(b)} rows; differing rows={differences}')
        if len(a)!=160:
            raise AssertionError(f'Unexpected number of rows: {len(a)}')
        print('PASS: 160/160 rows EXACT; both sigmoid and step, short and long challenges,',
              'including the packed delayed and immediate bit-level predictions.')
        # Restart safe without recomputing stored data.
        run([sys.executable,str(PARALLEL),'--grid',str(gpath),'--out',str(parallel),
             '--workers','2','--chunk-groups','2','--resume'])
        if rows(parallel)!=a:
            raise AssertionError('Resume changed saved results')
        print('PASS: repeat parallel resume unchanged; no duplicate data')


if __name__=='__main__':
    main()
