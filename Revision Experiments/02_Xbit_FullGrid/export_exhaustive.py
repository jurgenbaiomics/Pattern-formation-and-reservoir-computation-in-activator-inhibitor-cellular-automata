#!/usr/bin/env python3
"""Export a compact CSV for Figure 6 analysis from completed SQLite results."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sqlite3
import json
from figure6_exhaustive import DATABASE,MANIFEST


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    out=args.out.resolve()
    m=json.loads((out/MANIFEST).read_text())
    conn=sqlite3.connect(f'file:{out/DATABASE}?mode=ro',uri=True)
    target=int(m['row_count'])
    actual=int(conn.execute('SELECT COUNT(*) FROM evaluations').fetchone()[0])
    if actual!=target:raise RuntimeError(f'Not complete ({actual}/{target}); refusing publication export')
    path=out/'figure6_exhaustive_results.csv'
    cols=('family','tuning','Ra','Ri','Wa','Wi','challenge','horizon',
          'write_percentage','projection_seed','correct_bits','immediate_correct_bits',
          'total_bits','delayed_accuracy','immediate_accuracy','origin')
    with path.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.writer(fh);writer.writerow(cols)
        query=('SELECT family,tuning_key,Ra,Ri,Wa_tenths,Wi_tenths,horizon,write_percentage,'
              'projection_seed,delayed_correct,immediate_correct,total_bits,origin FROM evaluations')
        for fam,t,ra,ri,wa,wi,h,w,s,nc,ni,n,origin in conn.execute(query):
            writer.writerow((fam,t,ra,ri,wa/10,wi/10,f'{h}/{w}',h,w,s,nc,ni,n,nc/n,ni/n,origin))
    summary=out/'figure6_exhaustive_tuning_means.csv'
    with summary.open('w',newline='',encoding='utf-8') as fh:
        writer=csv.writer(fh)
        writer.writerow(('family','tuning','challenge','n_geometries','n_trials','mean_delayed_accuracy',
                         'mean_immediate_accuracy','note'))
        q=('SELECT family,tuning_key,horizon,write_percentage,COUNT(*),'
           'COUNT(DISTINCT Ra||":"||Ri||":"||Wa_tenths||":"||Wi_tenths),'
           'AVG(delayed_correct * 1.0 / total_bits),AVG(immediate_correct * 1.0 / total_bits) '
           'FROM evaluations GROUP BY family,tuning_key,horizon,write_percentage '
           'ORDER BY family,CAST(tuning_key AS REAL),horizon,write_percentage')
        for fam,t,h,w,n,k,delayed,immediate in conn.execute(q):
            writer.writerow((fam,t,f'{h}/{w}',k,n,delayed,immediate,
                  'Descriptive grid mean; uncertainty must preserve complete geometry profiles'))
    conn.close()
    print(f'Exported {actual:,} rows: {path}')
    print(f'Exported descriptive tuning means: {summary}')


if __name__=='__main__':main()
