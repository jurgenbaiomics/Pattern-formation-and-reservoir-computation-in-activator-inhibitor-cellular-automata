"""Windows entrypoint, separate scientific numerical/plot processes to avoid OpenMP collisions.

Execute stages explicitly. Use --resume after interruption; verified complete units are
retained, and incomplete units are NEVER silently overwritten.
"""
from pathlib import Path
import argparse,subprocess,sys,json,os
from wide_design import (lock_create,lock_read,plan,check_assets,SCREEN_CONFIGS,
                         CONFIRM_CONFIGS,SCREEN_GRID,DENSE_GRID)

def call(root,name,*args):
    cmd=[sys.executable,str(root/name),*map(str,args)]
    # Prevent BLAS oversubscription on Windows and isolate numerical/plot processes.
    env=os.environ.copy()
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    ret=subprocess.run(cmd,cwd=root,check=False,env=env)
    if ret.returncode:raise RuntimeError(f'{name} returned {ret.returncode}; verify previous steps')

def preflight(root,device):
    import torch, sklearn,scipy,pandas,numpy,matplotlib
    hashes=check_assets(root)
    print(json.dumps({'status':'PREFLIGHT_PASS','screen_configurations':24,'confirm_unseen_configurations':12,
         'screen_lambda_levels':len(SCREEN_GRID),'tune_lambda_levels':len(DENSE_GRID),
         'stageB_selected_configurations':8,'four_xbit_conditions':True,
         'CUDA_available':bool(torch.cuda.is_available()),'requested_device':device,
         'note':'Device --cuda request fails closed if unavailable',
         'original_source_hashes':hashes},indent=2))

def main():
    parser=argparse.ArgumentParser(description='Paper II: stratified five-probe parameter survey with independent confirmation')
    parser.add_argument('command',choices=('preflight','prepare','screen','select','tune','confirm','verify','plot','smoke'))
    parser.add_argument('--out',default='PAPER2_WIDE_RESULTS')
    parser.add_argument('--stage',choices=('screen','tune','confirm'),default='screen')
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--mnist-npz',default=None)
    parser.add_argument('--resume',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parent;out=Path(args.out).resolve()
    if args.command=='preflight':
        preflight(root,args.device);return
    if args.command=='smoke':
        lock_create(out,root,plan(smoke=True,device='cpu'))
        for command,stage in [('wide_stage.py','screen'),('wide_check.py','screen')]:
            call(root,command,stage,out,'0') if command=='wide_stage.py' else call(root,command,stage,out)
        call(root,'wide_select.py',out)
        for stage in ('tune','confirm'):
            call(root,'wide_stage.py',stage,out,'0')
            call(root,'wide_check.py',stage,out)
        call(root,'wide_plot.py',out)
        print('SYNTHETIC QA ONLY: all stages verified; plots are not publication evidence.')
        return
    if args.command=='prepare':
        lock_create(out,root,plan(smoke=False,device=args.device,mnist_npz=args.mnist_npz))
        print(f'DESIGN LOCKED at {out}; no data computed; run SCREEN next')
        return
    lock_read(out,root)
    if args.command in ('screen','tune','confirm'):
        call(root,'wide_stage.py',args.command,out,str(int(args.resume)))
    elif args.command=='verify':
        call(root,'wide_check.py',args.stage,out)
    elif args.command=='select':
        call(root,'wide_select.py',out)
    elif args.command=='plot':
        call(root,'wide_plot.py',out)

if __name__=='__main__':main()
