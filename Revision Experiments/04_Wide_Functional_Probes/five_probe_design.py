"""Frozen five-probe design. CA is the object of study, not a benchmark architecture."""
from __future__ import annotations
from pathlib import Path
import hashlib, json

RELEASE = 'PAPER2-FIVE-FUNCTIONAL-PROBES-DENSE/2.0'
LAMBDAS = tuple(round(k / 100, 2) for k in range(20, 181, 5))  # 33 levels, 0.20..1.80 inclusive, 0.05 increments
REFERENCE_LAMBDA = 0.80
GEOMETRY = {'Ra': 4, 'Ri': 2, 'Wa': 0.30, 'Wi': 0.60}
# The first number is a historical file label: 20 or 60 time slots after the first
# 5 signal bits, internally 19 or 59 repeated distractors and one cue.
# The second number is the nominal spatial write density (%).
XBIT_CONDITIONS = (('20/30',19,.30),('20/60',19,.60),('60/30',59,.30),('60/60',59,.60))
RUNNER_FILES = ('five_probe.py','five_probe_design.py','five_probe_xbit.py',
                'five_probe_mnist.py','five_probe_verify.py','five_probe_plot.py')
FROZEN_SOURCES = {
 'source/fresh_xmem.py':'55e072328ab8c501a302e357b58eaae8b3cdfcd8b4f4fbab419d73373a3d2543',
 'source/original_mnist_ca.py':'4b42f379fafddf2fabe2ca284b8f019486db24bdd9767a54642cc7643eba6f67',
 'source/r105_core.py':'12a67248c4d775081cee01504dd98a007c6a5368e14c09af00472641bc673040',
}
def sha_file(p:Path):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
    return h.hexdigest()
def digest(doc):return hashlib.sha256(json.dumps(doc,sort_keys=True,separators=(',',':'),ensure_ascii=True).encode()).hexdigest()
def write_json(p:Path,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
def check_sources(root:Path):
    actual={}
    for relative,expected in FROZEN_SOURCES.items():
        path=root/relative
        if not path.is_file():raise RuntimeError('Missing original source: '+str(path))
        a=sha_file(path)
        if a!=expected:raise RuntimeError(f'Frozen source changed: {relative}: {a} != {expected}')
        actual[relative]=a
    return actual
def runner_hashes(root:Path):return {s:sha_file(root/s) for s in RUNNER_FILES}

def design(*,runs=5,train_n=1600,val_n=400,test_n=2000,device='cuda',smoke=False,mnist_npz=None):
    if runs<1 or min(train_n,val_n,test_n)<20:raise ValueError('Invalid number of runs or split size')
    if train_n+val_n>60000 or test_n>10000:raise ValueError('Official MNIST partition exceeded')
    return {
      'release':RELEASE,'mode':'SYNTHETIC_SOFTWARE_QA_ONLY' if smoke else 'OFFICIAL_MNIST',
      'question':'How do four original X-bit challenges and MNIST spatial separability respond to the SAME activator-inhibitor CA relaxation sweep?',
      'geometry':GEOMETRY,'lambda_grid':list(LAMBDAS),'reference_lambda':REFERENCE_LAMBDA,
      'scan_descriptor':{'min':0.20,'max':1.80,'step':0.05,'number_of_levels':33,'grid_locked_before_dense_results':True},
      'runs':runs,'memory_base_seed':918521,'base_seed':917431,
      'xbit_conditions':[{'label':label,'nominal_horizon':int(label[:2]),'distractor_count':d,'injection_fraction':f}
           for label,d,f in XBIT_CONDITIONS],
      'xbit':{'side':24,'input_bit_count':5,'reservoir_updates_per_token':2,'pooled_block':3,
              'alpha_ridge':10.0,'fold_seed':90311,'cv_folds':4,'input_mask_seed':15113,
              'all_five_bit_episodes':32,'source_task_files':'five_bit_20/60_dist_32',
              'write_mode':'corrected exact overwrite, fixed seeded spatial mapping; not historical executable',
              'primary_readout':'single linear ridge across all five response positions',
              'secondary_readout':'five separately fitted position-aware ridge readouts',
              'additional_controls':['immediate decoding','per-bit accuracy','full-word exact accuracy','cue-state dispersion']},
      'mnist':{'train_n':train_n,'val_n':val_n,'test_n':test_n,'iterations':5,'ld':28,'rep':1,'pool':2,
               'alpha_ridge_classifier':10.0,'official_training_pool':60000,
               'official_test_pool':10000,'mnist_npz':str(mnist_npz) if mnist_npz else None,
               'historical_largest_N':2000,'N_definition':'1600 training + 400 validation = 2000 development; independent official test N=2000'},
      'selection_policy':'All 33 lambda levels (0.2..1.8, step 0.05) and four Xbit conditions predeclared; no test-set model selection; ridge alpha 10 fixed',
      'paired_design':'Within each task, run shares initial input masks/splits across lambda. Xbit short/long use shared initial codewords and masks; two densities use nested prefix of the same seed permutation.',
      'interpretation_limits':['Different input protocols, not directly comparable capacity scores',
            'Xbit is corrected and reset between episodes, NOT historical Figures 6-7 reproduction',
            'Xbit four labels inferred from original input file and C++ CLI: historical launch command provenance unknown',
            'No claims of prephenotypic temporal precedence, dynamical criticality or superior CA architecture',
            'Five seeded runs give descriptive bootstrap uncertainty; MNIST test images can overlap across seeds',
            'Dense sampling follows inspection of the seven-point pilot; it is a prespecified follow-up grid but not a blind pre-registered confirmatory study',
            'This is a 33-point numerical scan, not a continuum or a test of a formal dynamical phase transition',
            'Only one spatial interaction geometry; no inference of universality or broad regime optima'],
      'source_hashes':FROZEN_SOURCES, 'device_requested':device,
    }

def create_lock(out:Path,doc:dict,root:Path):
    if out.exists() and any(out.iterdir()):raise RuntimeError(f'Output already contains files: {out}. Use a NEW directory; no silent overwrite.')
    check_sources(root);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'DESIGN_LOCK.json',{'design':doc,'design_sha256':digest(doc),'runner_hashes':runner_hashes(root)})
def check_lock(out:Path,root:Path):
    lock=json.loads((out/'DESIGN_LOCK.json').read_text(encoding='utf-8'))
    if lock['design_sha256']!=digest(lock['design']):raise RuntimeError('Design SHA mismatch')
    if lock.get('runner_hashes')!=runner_hashes(root):raise RuntimeError('Experiment code changed after freezing')
    if lock['design']['source_hashes']!=check_sources(root):raise RuntimeError('Source SHA mismatch')
    return lock['design']
