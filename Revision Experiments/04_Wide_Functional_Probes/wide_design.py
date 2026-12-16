"""Frozen stratified design for Paper II's five functional probes.

Stage A: 24 exploratory spatial/ratio configurations, nine lambdas, two seeds,
         validation only (MNIST official test partition never evaluated).
Stage B: eight geometry-stratified representatives, 33 lambdas, five NEW seeds.
Stage C: 12 wholly held-out spatial/ratio configurations, nine lambdas,
         five NEW seeds. No configuration is selected using test outcomes.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

RELEASE = 'PAPER2-WIDE-FIVE-PROBE/1.0'
# Eight within-paper-range screening geometries (5 nested, 3 nonnested).
SCREEN_GEOMETRIES = ((1,3),(2,2),(2,3),(3,2),(3,4),(4,2),(4,3),(4,4))
# Four NEW geometry classes, including nonnested footprints outside the old Ra<=4 grid.
CONFIRM_GEOMETRIES = ((2,5),(5,2),(5,4),(5,5))
WEIGHT_SETS = ((2.0,0.30,0.60),(3.0,0.20,0.60),(4.0,0.20,0.80))
CONDITIONS = (('20/30',19,0.30),('20/60',19,0.60),('60/30',59,0.30),('60/60',59,0.60))
SCREEN_GRID = tuple(round(k / 10,2) for k in (2,4,6,8,10,12,14,16,18))
DENSE_GRID = tuple(round(k/100,2) for k in range(20,181,5))
REFERENCE = 0.8
TARGET_RATIO_COUNTS = {2.0:3,3.0:3,4.0:2}
FROZEN_ORIGINAL_SHA = {
 'source/fresh_xmem.py':'55e072328ab8c501a302e357b58eaae8b3cdfcd8b4f4fbab419d73373a3d2543',
 'source/original_mnist_ca.py':'4b42f379fafddf2fabe2ca284b8f019486db24bdd9767a54642cc7643eba6f67',
 'source/r105_core.py':'12a67248c4d775081cee01504dd98a007c6a5368e14c09af00472641bc673040',
}
CODE_FILES = ('wide_probe.py','wide_design.py','wide_compute.py','wide_verify.py','wide_plot.py','wide_selection.py','wide_stage.py','wide_check.py','wide_select.py','five_probe_xbit.py','five_probe_design.py')


def file_sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()

def digest(o):return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def save_json(p,doc):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(doc,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')

def cfg(ra,ri,ratio,wa,wi):
    return {'id':f'Ra{ra}_Ri{ri}_Q{int(ratio)}', 'Ra':ra,'Ri':ri,'ratio':ratio,
            'Wa':wa,'Wi':wi,'geometry_class':'nonnested' if ra>ri else 'nested'}

SCREEN_CONFIGS=tuple(cfg(ra,ri,*weight) for ra,ri in SCREEN_GEOMETRIES for weight in WEIGHT_SETS)
CONFIRM_CONFIGS=tuple(cfg(ra,ri,*weight) for ra,ri in CONFIRM_GEOMETRIES for weight in WEIGHT_SETS)


def check_assets(root):
    found={}
    for rel,expected in FROZEN_ORIGINAL_SHA.items():
        actual=file_sha(root/rel)
        if actual!=expected:raise RuntimeError(f'Source integrity failure {rel}: {actual} != {expected}')
        found[rel]=actual
    from five_probe_xbit import check_historical_tokens
    for d in (19,59):check_historical_tokens(root,d)
    return found


def code_hashes(root):return {rel:file_sha(root/rel) for rel in CODE_FILES}


def plan(smoke=False,device='cuda',mnist_npz=None):
    out={
      'release':RELEASE,'mode':'SYNTHETIC_QA_ONLY' if smoke else 'OFFICIAL_MNIST',
      'question':'Within one activator-inhibitor model family, how do four temporal-memory challenges and MNIST respond to relaxation across diverse spatial coupling settings?',
      'screen_configs':list(SCREEN_CONFIGS),'confirmation_configs':list(CONFIRM_CONFIGS),
      'stage_lambdas':{'screen':list(SCREEN_GRID),'tune':list(DENSE_GRID),'confirm':list(SCREEN_GRID)},
      'ratio_target':{str(k):v for k,v in TARGET_RATIO_COUNTS.items()},
      'seeds':{'screen':[510001,510998],'tune':[620001,620998,621995,622992,623989],
               'confirm':[730001,730998,731995,732992,733989]},
      'mnist':{'screen_train':500,'screen_val':200,'final_train':1600,'final_val':400,'final_test':2000,
               'iterations':5,'pool':2,'alpha':10.0,'ld':28,'rep':1,
               'data_npz':str(Path(mnist_npz).resolve()) if mnist_npz else None},
      'xbit':{'side':24,'steps_per_token':2,'pool':3,'alpha':10.0,'mask_seed':15113,
              'all_sequences':32,'folds':4,'conditions':[{'label':n,'distractors':d,'write_fraction':frac} for n,d,frac in CONDITIONS]},
      'reference_lambda':REFERENCE,'device':device,
      'stage_policies':{
        'screen':'Development train/validation only; NO test feature extraction, prediction or label use; nine predeclared lambdas; 24 stratified configurations',
        'selection':'One validation-profile medoid per screening geometry, constrained to ratio quotas 3/3/2 and anchor Ra4_Ri2_Q2; no test outcomes used',
        'tune':'Eight representative configurations; entire 33-point lambda profile, new seeds; fixed ridge alpha; no winner chosen by test',
        'confirm':'Twelve previously unseen geometry-ratio configurations; nine lambda levels and new seeds; no outcome-dependent parameter choice',
      },
      'interpretation_limits':[
        'The 24+12 spatial parameter settings form a stratified design, not a probability sample of all possible cellular systems.',
        'X-bit uses corrected input overwrite and episode resets, not historical executable/weighted score.',
        'Screening X-bit uses four-fold held-out episode readouts, not an untouched new episode population.',
        'MNIST test may have overlapping images across different seeded draws, and tests all predeclared settings rather than tuning to the test.',
        'Stage B is selected after Stage A validation data; Stage C uses unscreened geometries and distinct seeds.',
        'Ridge weights are refitted at every parameter setting; functional decodability is measured, not a fixed trained sensor.',
        'No mechanistic criticality, universal optimum, prephenotypic precedence or advantage over another CA architecture is established.',
      ],
      'source_hashes':FROZEN_ORIGINAL_SHA,
    }
    if smoke:
        out['screen_configs']=[x for x in SCREEN_CONFIGS if (x['Ra'],x['Ri']) in ((1,3),(4,2))]
        out['confirmation_configs']=[x for x in CONFIRM_CONFIGS if (x['Ra'],x['Ri']) in ((2,5),(5,2)) and x['ratio']==2.0]
        out['stage_lambdas']={'screen':[0.6,0.8,1.0,1.2], 'tune':[0.6,0.8,1.0,1.2], 'confirm':[0.6,0.8,1.0,1.2]}
        out['seeds']={'screen':[510001],'tune':[620001],'confirm':[730001]}
        out['mnist'].update(screen_train=60,screen_val=30,final_train=60,final_val=30,final_test=30)
        out['ratio_target']={'2.0':1,'3.0':1,'4.0':0}
    return out


def lock_create(out,root,design):
    out=Path(out)
    if out.exists() and any(out.iterdir()):
        raise RuntimeError(f'Refusing to overwrite existing directory: {out}')
    check_assets(root);out.mkdir(parents=True,exist_ok=True)
    doc={'design':design,'design_sha256':digest(design),'code_hashes':code_hashes(root)}
    save_json(out/'DESIGN_LOCK.json',doc)
    return doc


def lock_read(out,root):
    doc=json.loads((Path(out)/'DESIGN_LOCK.json').read_text(encoding='utf-8'))
    if digest(doc['design'])!=doc['design_sha256']:raise RuntimeError('Design lock hash changed')
    if code_hashes(root)!=doc['code_hashes']:raise RuntimeError('Frozen code files changed')
    if check_assets(root)!=doc['design']['source_hashes']:raise RuntimeError('Frozen source mismatch')
    return doc['design']


def seed_id(stage,seed):return int(seed) + (1000000 if stage=='screen' else 2000000 if stage=='tune' else 3000000)
