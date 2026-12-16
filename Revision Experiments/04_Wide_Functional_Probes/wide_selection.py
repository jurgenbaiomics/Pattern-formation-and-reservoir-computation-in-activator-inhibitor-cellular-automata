"""Validation-only, quota-constrained medoid choice; no official MNIST test used."""
from __future__ import annotations
from pathlib import Path
import json,itertools
import numpy as np
import pandas as pd
from wide_design import lock_read,SCREEN_GEOMETRIES,digest,save_json,file_sha


def choose(stage_root,doc):
    if not (stage_root/'VERIFY_PASS.json').exists():
        raise RuntimeError('Stage A must pass replay verification before selection')
    mn=pd.read_csv(stage_root/'MNIST_PER_RUN.csv')
    xb=pd.read_csv(stage_root/'XBIT_PER_RUN.csv')
    if 'mnist_test' in mn.columns or any('test' in c for c in mn.columns):
        raise RuntimeError('Screen contains MNIST test results; selection prohibited')
    screen=doc['screen_configs'];lambdas=doc['stage_lambdas']['screen']
    geometries=sorted(set((c['Ra'],c['Ri']) for c in screen))
    expected=set((c['id'] for c in screen))
    if set(mn.config_id)!=expected or set(xb.config_id)!=expected:
        raise RuntimeError('Incomplete stage A configuration coverage')
    profile={}
    for c in screen:
        cid=c['id'];m=mn[mn.config_id==cid];x=xb[xb.config_id==cid]
        mv=m.groupby('lambda').mnist_val.mean().reindex(lambdas).to_numpy()
        act=m.groupby('lambda').activity.mean().reindex(lambdas).to_numpy()
        xx=np.array([x[x.condition==label].groupby('lambda').memory.mean().reindex(lambdas).to_numpy()
                     for label in ('20/30','20/60','60/30','60/60')])
        if not (np.isfinite(mv).all() and np.isfinite(act).all() and np.isfinite(xx).all()):
            raise RuntimeError('Nonfinite/incomplete validation profile')
        profile[cid]=(mv,xx,act)
    costs={}
    for ra,ri in geometries:
        subset=[c for c in screen if (c['Ra'],c['Ri'])==(ra,ri)]
        median_m=np.median([profile[c['id']][0] for c in subset],axis=0)
        median_x=np.median([profile[c['id']][1] for c in subset],axis=0)
        median_a=np.median([profile[c['id']][2] for c in subset],axis=0)
        for c in subset:
            m,x,a=profile[c['id']]
            # Dimensionless equal-block loss. Select typical PROFILES, not maximum accuracy.
            cost=(np.mean(((m-median_m)/0.10)**2)
                 +np.mean(((x-median_x)/0.05)**2)
                 +np.mean(((a-median_a)/0.25)**2))/3.0
            costs[c['id']]=float(cost)
    quotas={float(k):int(v) for k,v in doc['ratio_target'].items()}
    available=sorted(quotas)
    best=None
    for ratios in itertools.product(available,repeat=len(geometries)):
        if any(sum(q==r for q in ratios)!=quotas[r] for r in available):continue
        assignments=[next(c for c in screen if (c['Ra'],c['Ri'])==g and c['ratio']==r)
                     for g,r in zip(geometries,ratios)]
        # Required historical anchor, not a post-result cherry-picked winner.
        anchor=[c for c in assignments if c['Ra']==4 and c['Ri']==2]
        if len(anchor)!=1 or anchor[0]['ratio']!=2.0:continue
        objective=sum(costs[c['id']] for c in assignments)
        key=(round(objective,12),tuple(c['id'] for c in assignments))
        if best is None or key<best[0]:best=(key,assignments)
    if best is None:raise RuntimeError('Cannot satisfy prespecified geometry/ratio quotas and anchor')
    return best[1],costs


def select(out,root):
    doc=lock_read(out,root)
    stage_root=out/'stages'/'screen'
    path=out/'SELECTION_LOCK.json'
    if path.exists():raise RuntimeError('Selection already locked, refusing overwrite')
    selected,costs=choose(stage_root,doc)
    lock={'status':'FROZEN_AFTER_SCREEN_VALIDATION_ONLY',
          'selected_configs':selected,
          'selected_config_ids':[c['id'] for c in selected],
          'selection_method':'one representative per geometry; ratio quotas 3/3/2 (QA 1/1/0); profile-medoid minimisation; anchor Ra4_Ri2_Q2',
          'screen_mnist_csv_sha256':file_sha(stage_root/'MNIST_PER_RUN.csv'),
          'screen_xbit_csv_sha256':file_sha(stage_root/'XBIT_PER_RUN.csv'),
          'screen_verify_sha256':file_sha(stage_root/'VERIFY_PASS.json'),
          'profile_medoid_costs':costs,
          'design_sha256':digest(doc),
          'test_used_for_selection':False}
    save_json(path,lock)
    print(json.dumps({'selection_status':lock['status'],'selected':lock['selected_config_ids'],
                      'test_used':False},indent=2),flush=True)
    return selected


def read_selection(out,doc):
    p=out/'SELECTION_LOCK.json'
    x=json.loads(p.read_text(encoding='utf-8'))
    a=out/'stages'/'screen'
    if x['design_sha256']!=digest(doc) or x['test_used_for_selection']:
        raise RuntimeError('Selection lock invalid')
    for key,rel in [('screen_mnist_csv_sha256','MNIST_PER_RUN.csv'),
                    ('screen_xbit_csv_sha256','XBIT_PER_RUN.csv'),
                    ('screen_verify_sha256','VERIFY_PASS.json')]:
        if x[key]!=file_sha(a/rel):raise RuntimeError('Screen evidence changed after selection')
    return x['selected_configs']
